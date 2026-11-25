import csv
import json
import os
import random
import re
import sys
import time
from collections import Counter, deque

import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

# CẤU HÌNH
BASE_URL = "https://hasaki.vn/danh-muc/suc-khoe-lam-dep-c3.html?p={page}"
START_PAGE = 1
MAX_PAGE = 40  
DETAIL_LIMIT = None  
DETAIL_AFTER_EACH_PAGE = True
FAIL_FAST_AFTER = 5  # nếu 5 sản phẩm đầu tải được trang nhưng không có danh mục -> dừng
DETAIL_DELAY = (2.5, 5.0)  # nghỉ ngẫu nhiên (giây) sau khi mở mỗi trang chi tiết, tránh bị chặn
BLOCK_STREAK_LIMIT = 5  # số trang chi tiết liên tiếp không tải được nội dung -> có khả năng bị chặn
COOLDOWN_SECONDS = 180  # nghỉ trước khi mở lại trình duyệt nghi bị chặn
MAX_RESTARTS = 5  # mở lại trình duyệt tối đa bao nhiêu lần trong một lần chạy
EXPECTED_PER_PAGE = 40  # mỗi trang danh sách có 40 sản phẩm; thấy ít hơn ~90% thì cuộn lại
DESC_MAX, ING_MAX, USAGE_MAX = 6000, 4000, 2000  # giới hạn độ dài văn bản lưu vào file
HEADLESS = False
RESUME = True

OUTPUT_DIR = os.path.join("data", "crawl")
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_CSV = os.path.join(OUTPUT_DIR, "hasaki_catalog.csv")
OUTPUT_XLSX = os.path.join(OUTPUT_DIR, "hasaki_catalog.xlsx")
SLIM_CSV = os.path.join(OUTPUT_DIR, "hasaki_catalog_slim.csv")
# Dữ liệu THÔ (nguyên văn text của card / trang chi tiết) để phân tích lại mà không cần crawl lại
RAW_CARDS = os.path.join(OUTPUT_DIR, "hasaki_raw_cards.jsonl")
RAW_DETAIL = os.path.join(OUTPUT_DIR, "hasaki_raw_detail.jsonl")
DIAG_DETAIL = os.path.join(OUTPUT_DIR, "debug_detail_diag.jsonl")


COLS = [
    "product_id",
    "product_name",
    "brand",
    "subtitle",
    "category_top",
    "category_leaf",
    "category_path",
    "price",
    "original_price",
    "discount_pct",
    "rating",
    "rating_count",
    "sold_count",
    "qa_count",
    "skin_type",
    "volume",
    "origin",
    "barcode",
    "description",
    "ingredients",
    "usage",
    "specs_json",
    "product_url",
    "image_url",
    "page",
    "detail_done",
]
LONG_COLS = ["description", "ingredients", "usage", "specs_json"]
TEXT_COLS = [
    "subtitle", "category_top", "category_leaf", "category_path", "skin_type",
    "volume", "origin", "barcode", "description", "ingredients", "usage",
    "specs_json", "image_url",
]
INT_COLS = [
    "product_id",
    "price",
    "original_price",
    "discount_pct",
    "rating_count",
    "sold_count",
    "qa_count",
    "page",
]

# Với mỗi link /san-pham/, thẻ cha lớn nhất vẫn chỉ chứa đúng 1 sản phẩm => "card"
JS_EXTRACT = r"""
const out = [], seen = new Set();
const bad = s => !s || s.startsWith('data:') || s.includes('base64') ||
                /placeholder|loading|blank|lazy\.(gif|png|svg)/i.test(s);
const area = el => { const r = el.getBoundingClientRect(); return r.width * r.height; };

document.querySelectorAll('a[href*="/san-pham/"]').forEach(a => {
  const url = a.href.split('?')[0].split('#')[0];
  if (seen.has(url)) return;
  let card = a;
  while (card.parentElement && card.parentElement !== document.body) {
    const p = card.parentElement;
    const urls = new Set([...p.querySelectorAll('a[href*="/san-pham/"]')]
                         .map(x => x.href.split('?')[0].split('#')[0]));
    if (urls.size > 1) break;
    card = p;
  }
  let img = '', imgScore = -1, fb = '', fbArea = 0;
  card.querySelectorAll('img').forEach(im => {
    const c = [im.currentSrc, im.src, im.getAttribute('data-src'),
               im.getAttribute('data-lazy-src'), im.getAttribute('data-original')];
    const ss = im.getAttribute('srcset') || im.getAttribute('data-srcset');
    if (ss) c.push(ss.split(',')[0].trim().split(' ')[0]);
    const src = c.find(x => !bad(x));
    if (!src) return;
    const ar = area(im);
    if (/catalog\/product/i.test(src)) {
      if (ar >= imgScore) { img = src; imgScore = ar; }
    } else if (ar > fbArea && ar > 10000) { fb = src; fbArea = ar; }
  });
  const h2 = card.querySelector('h2, h3');
  seen.add(url);
  out.push({
    url: url,
    name: (h2 && h2.innerText) || a.getAttribute('title') || '',
    img: img,
    img_fallback: fb,
    text: card.innerText || ''
  });
});
return out;
"""

JS_DETAIL = r"""
window.scrollTo(0, 0);
const txt = el => ((el && (el.innerText || el.textContent)) || '').replace(/\s+/g, ' ').trim();
const isType = (d, t) => d && [].concat(d['@type'] || []).includes(t);
const ld = [];
document.querySelectorAll('script[type="application/ld+json"]').forEach(s => {
  try {
    const d = JSON.parse(s.textContent);
    (Array.isArray(d) ? d : (d['@graph'] || [d])).forEach(x => ld.push(x));
  } catch (e) {}
});

// ---------- DANH MỤC ----------
let crumbs = [], crumbs_src = '';
ld.forEach(d => {
  if (!crumbs.length && isType(d, 'BreadcrumbList') && d.itemListElement) {
    crumbs = [...d.itemListElement].sort((a, b) => (a.position || 0) - (b.position || 0))
      .map(i => String(i.name || (i.item && i.item.name) || '').trim()).filter(Boolean);
    if (crumbs.length) crumbs_src = 'ld_breadcrumb';
  }
});
if (!crumbs.length) {
  const sel = '[class*="breadcrumb" i] a, [id*="breadcrumb" i] a, nav[aria-label*="breadcrumb" i] a,' +
              ' [itemtype*="BreadcrumbList"] a';
  crumbs = [...document.querySelectorAll(sel)].map(txt).filter(Boolean);
  if (crumbs.length) crumbs_src = 'dom_breadcrumb';
}
if (!crumbs.length) {
  const m = document.querySelector('meta[name="product:category"]');
  if (m && m.content) { crumbs = [m.content.trim()]; crumbs_src = 'meta_product_category'; }
}

// ---------- THÔNG TIN SẢN PHẨM (JSON-LD Product) ----------
let prod = {};
ld.forEach(d => { if (!prod.name && isType(d, 'Product')) prod = d; });
const ag = prod.aggregateRating || {};
const ld_image = [].concat(prod.image || []).filter(x => typeof x === 'string')[0] || '';

// ---------- CÁC KHỐI NỘI DUNG THEO ID ----------
const section = id => {
  const el = document.getElementById(id);
  if (!el) return '';
  const h = el.querySelector('h2');
  let t = txt(el);
  const ht = txt(h);
  if (ht && t.startsWith(ht)) t = t.slice(ht.length).trim();
  return t;
};
const specs = [];
const specEl = document.getElementById('SpecificationInfo');
if (specEl) specEl.querySelectorAll('tr').forEach(tr => {
  const tds = tr.querySelectorAll('td, th');
  if (tds.length >= 2) {
    const k = txt(tds[0]), v = txt(tds[1]);
    if (k) specs.push([k, v]);
  }
});

// ---------- SỐ HỎI ĐÁP, ẢNH THƯ VIỆN ----------
const bodyText = (document.body && document.body.innerText) || '';
const qa = bodyText.match(/(\d[\d.,]*)\s*Hỏi đáp/);
const gallery = [];
document.querySelectorAll('img[alt*="ảnh"]').forEach(im => {
  const s = im.currentSrc || im.src || im.getAttribute('data-src') || '';
  if (/catalog\/product/.test(s) && !gallery.includes(s)) gallery.push(s);
});

const h1 = document.querySelector('h1');
const og = document.querySelector('meta[property="og:image"]');
const metaDesc = document.querySelector('meta[name="description"]') ||
                 document.querySelector('meta[property="og:description"]');
return {
  crumbs: crumbs, crumbs_src: crumbs_src,
  ld_image: ld_image, sku: String(prod.sku || ''), barcode: String(prod.mpn || ''),
  rating_value: ag.ratingValue || null, review_count: ag.reviewCount || null,
  description: section('DescriptionInfo'),
  ingredients: section('IngredientInfo'),
  usage: section('GuideInfo'),
  specs: specs,
  qa_count: qa ? qa[1] : '',
  gallery: gallery.slice(0, 10),
  og: og ? og.content : '',
  meta_desc: metaDesc ? (metaDesc.content || '') : '',
  diag: {
    title: document.title, h1: txt(h1), n_ld: ld.length,
    has_sections: ['DescriptionInfo', 'SpecificationInfo', 'IngredientInfo', 'GuideInfo']
                    .map(i => !!document.getElementById(i)),
  },
};
"""

JS_SCROLL = "window.scrollBy(0, Math.floor(window.innerHeight * 0.6));"
JS_BOTTOM = (
    "return (window.innerHeight + window.scrollY) >="
    " document.body.scrollHeight - 5;"
)
JS_TOP = "window.scrollTo(0, 0);"


# TIỆN ÍCH
def clean(s):
  """Chỉ chuẩn hóa khoảng trắng/xuống dòng. KHÔNG xóa bất kỳ ký tự nào
  (giữ ₫, ★, ', #, [ ], emoji...). Việc làm sạch sâu sẽ thực hiện ở bước tiền xử lý."""
  return re.sub(r"\s+", " ", str(s) if s else "").strip()


def money(s):
  d = re.sub(r"\D", "", s or "")
  return int(d) if d else None


def parse_sold(text):
  """'1.4k/tháng' -> 1400; '350/tháng' -> 350; '1.200/tháng' -> 1200."""
  m = re.search(r"([\d.,]+)\s*([kKmM]?)\s*/\s*tháng", text)
  if not m:
    return None
  num, unit = m.group(1), m.group(2).lower()
  if unit:
    val = float(num.replace(",", "."))
    return int(round(val * (1000 if unit == "k" else 1_000_000)))
  if re.fullmatch(r"\d{1,3}(\.\d{3})+", num):
    return int(num.replace(".", ""))
  try:
    return int(float(num.replace(",", ".")))
  except ValueError:
    return None


CUR = r"[đĐ₫]"
# Các dạng dòng "số liệu" trên card (không phải tên/thương hiệu)
META = [
    rf"[\d.,]+\s*{CUR}",
    r"-\s*\d+\s*%",
    r"\d{1,3}\s*%",
    r"\(\d+\)",
    r"[0-5][.,]\d\s*[★⭐]?",
    r".*/\s*tháng",
]


def is_meta(line):
  return any(re.fullmatch(p, line) for p in META)


def parse_card(raw):
  lines = [clean(l) for l in raw["text"].split("\n") if clean(l)]
  text = " ".join(lines)
  name = clean(raw["name"])

  # Giá: lấy mọi dòng dạng "370.000 ₫"; giá bán = nhỏ nhất, giá gốc = lớn nhất
  prices = [money(l) for l in lines if re.fullmatch(rf"[\d.,]+\s*{CUR}", l)]
  prices = [p for p in prices if p]
  if not prices:  # dự phòng: dòng chỉ gồm số tiền (ví dụ dạng 370.000)
    prices = [money(l) for l in lines if re.fullmatch(r"\d{1,3}(\.\d{3})+", l)]
    prices = [p for p in prices if p]
  price = min(prices) if prices else None
  original = (
      max(prices) if len(prices) > 1 and max(prices) != min(prices) else None
  )

  # % giảm giá
  m = next(
      (
          re.fullmatch(r"-\s*(\d+)\s*%", l)
          for l in lines
          if re.fullmatch(r"-\s*\d+\s*%", l)
      ),
      None,
  )
  discount = int(m.group(1)) if m else None

  # Điểm đánh giá: "4.9 ★" (ưu tiên có sao; dự phòng dòng chỉ có "4.9")
  m = re.search(r"(?<![\d.,])([0-5][.,]\d)\s*[★⭐]", text)
  if not m:
    m = next(
        (
            re.fullmatch(r"([0-5][.,]\d)\s*[★⭐]?", l)
            for l in lines
            if re.fullmatch(r"[0-5][.,]\d\s*[★⭐]?", l)
        ),
        None,
    )
  rating = float(m.group(1).replace(",", ".")) if m else None

  # Số lượt đánh giá:
  m = re.search(r"\((\d+)\)", text)
  rating_count = int(m.group(1)) if m else None

  sold = parse_sold(text)  # lượt bán / tháng

  # Thương hiệu = dòng ngay TRƯỚC tên; subtitle = dòng ngay SAU tên
  brand = subtitle = ""
  idx = next(
      (
          i
          for i, l in enumerate(lines)
          if name and (l == name or l.startswith(name[:15]))
      ),
      None,
  )
  if idx is not None:
    if idx > 0 and not is_meta(lines[idx - 1]):
      brand = lines[idx - 1]
    if idx + 1 < len(lines) and not is_meta(lines[idx + 1]):
      subtitle = lines[idx + 1]

  pid = re.search(r"-(\d+)\.html$", raw["url"])
  return {
      "product_id": pid.group(1) if pid else "",
      "product_name": name,
      "brand": brand,
      "subtitle": subtitle,
      "category_top": "",
      "category_leaf": "",
      "category_path": "",
      "price": price,
      "original_price": original,
      "discount_pct": discount,
      "rating": rating,
      "rating_count": rating_count,
      "sold_count": sold,
      "qa_count": None,
      "skin_type": "",
      "volume": "",
      "origin": "",
      "barcode": "",
      "description": "",
      "ingredients": "",
      "usage": "",
      "specs_json": "",
      "product_url": raw["url"],
      "image_url": raw["img"] or raw["img_fallback"],
      "page": None,
      "detail_done": False,
  }


def clean_crumbs(crumbs, product_name):
  """Bỏ các mục không phải danh mục (Trang chủ, tên sản phẩm...)."""
  out, pn = [], (product_name or "").lower()
  for c in crumbs:
    c = clean(c)
    if not c:
      continue
    if c.lower() in (
        "trang chủ",
        "home",
        "hasaki",
        "hasaki.vn",
        "danh mục",
        "sức khỏe - làm đẹp",
    ):
      continue
    if pn and (c.lower() == pn or c.lower().startswith(pn[:20])):
      continue
    if c not in out:
      out.append(c)
  return out


def pick_spec(specs, *keys):
  """Lấy giá trị đầu tiên trong bảng thông số có tên chứa một trong các từ khóa."""
  for k, v in specs:
    if v and any(key in k.lower() for key in keys):
      return clean(v)
  return ""


def to_int(s):
  d = re.sub(r"\D", "", str(s or ""))
  return int(d) if d else None


def apply_detail(r, info):
  """Ghi kết quả trang chi tiết vào 1 dòng. Trả về True nếu lấy được danh mục."""
  crumbs = clean_crumbs(info.get("crumbs") or [], r["product_name"])
  if crumbs:
    r["category_path"] = " > ".join(crumbs)
    r["category_top"] = crumbs[0]
    r["category_leaf"] = crumbs[-1]

  # Ảnh: lấy từ JSON-LD của sản phẩm (nhất quán, không phụ thuộc lazy-load).
  # KHÔNG dùng og:image: đó là banner 1200x630 tự sinh (og-image-auto), không phải ảnh sản phẩm.
  img = info.get("ld_image") or ""
  if not img and not r["image_url"]:
    gallery = info.get("gallery") or []
    img = gallery[0] if gallery else ""
  if img:
    r["image_url"] = img

  specs = [(clean(k), clean(v)) for k, v in (info.get("specs") or [])]
  if specs:
    r["specs_json"] = json.dumps(dict(specs), ensure_ascii=False)
    r["skin_type"] = pick_spec(specs, "loại da")
    r["volume"] = pick_spec(specs, "dung tích", "khối lượng", "trọng lượng")
    r["origin"] = pick_spec(specs, "xuất xứ thương hiệu")
  barcode = info.get("barcode") or pick_spec(specs, "barcode")
  if barcode:
    r["barcode"] = clean(barcode)
  for key, mx in (("description", DESC_MAX), ("ingredients", ING_MAX), ("usage", USAGE_MAX)):
    if info.get(key):
      r[key] = clean(info[key])[:mx]
  if info.get("qa_count"):
    r["qa_count"] = to_int(info["qa_count"])

  # Chỉ đánh dấu "đã xong" khi trang thật sự tải được (có breadcrumb hoặc có tiêu đề h1).
  # Trang bị chặn/trống KHÔNG được đánh dấu, để chạy lại sau.
  if crumbs or (info.get("diag") or {}).get("h1"):
    r["detail_done"] = True
  return bool(crumbs)


# FILE THÔ (JSONL)
def append_jsonl(path, records):
  with open(path, "a", encoding="utf-8") as f:
    for rec in records:
      f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_jsonl(path):
  if not os.path.exists(path):
    return []
  with open(path, encoding="utf-8") as f:
    return [json.loads(line) for line in f if line.strip()]


# CRAWL 
def scroll_and_collect(driver, store, pause):
  driver.execute_script(JS_TOP)
  time.sleep(1)
  for _ in range(80):
    for raw in driver.execute_script(JS_EXTRACT):
      old = store.get(raw["url"])
      if old is None:
        store[raw["url"]] = raw
      else:
        if not old["img"] and raw["img"]:
          old["img"] = raw["img"]
        if not old["img_fallback"] and raw["img_fallback"]:
          old["img_fallback"] = raw["img_fallback"]
        if len(raw["text"]) > len(old["text"]):
          old["text"] = raw["text"]
        if not old["name"] and raw["name"]:
          old["name"] = raw["name"]
    if driver.execute_script(JS_BOTTOM):
      break
    driver.execute_script(JS_SCROLL)
    time.sleep(pause)
  time.sleep(1.5)


def crawl_page(driver, page):
  driver.get(BASE_URL.format(page=page))
  time.sleep(4 + random.random() * 2)
  store = {}
  for attempt, pause in enumerate([0.6, 1.2, 2.0], start=1):
    scroll_and_collect(driver, store, pause)
    if len(store) >= EXPECTED_PER_PAGE * 0.9:
      break
    print(f"    lần {attempt}: mới thấy {len(store)} card -> cuộn lại")
  return list(store.values())


# LƯU / ĐỌC
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def to_frame(rows):
  df = pd.DataFrame(rows, columns=COLS)
  for c in INT_COLS:
    df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
  df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
  for c in TEXT_COLS:
    s = df[c].astype("object").where(df[c].notna(), "").astype(str)
    df[c] = s.map(lambda x: CTRL_RE.sub("", x)).replace("", pd.NA)
  return df


def save(rows):
  df = to_frame(rows)
  df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_ALL)
  df.to_excel(OUTPUT_XLSX, index=False)
  df.drop(columns=LONG_COLS).to_csv(
      SLIM_CSV, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_ALL
  )
  return df


def load_rows():
  if os.path.exists(OUTPUT_CSV):
    old = pd.read_csv(OUTPUT_CSV, encoding="utf-8-sig", dtype=str).fillna("")
    for c in COLS:
      if c not in old.columns:
        old[c] = ""
    rows = old[COLS].to_dict("records")
    for r in rows:
      r["detail_done"] = str(r["detail_done"]).lower() == "true"
      if "og-image-auto" in r["image_url"]:
        r["image_url"] = ""
    return rows
  return []


# GIAI ĐOẠN 1: DANH SÁCH
def phase1_list(driver, rows):
  seen = {r["product_url"] for r in rows}
  seen_ids = {str(r["product_id"]) for r in rows}
  start = START_PAGE
  if rows:
    pages = [int(r["page"]) for r in rows if str(r["page"]).isdigit()]
    if pages:
      start = max(pages) + 1
    print(f"[*] Tiếp tục cào danh sách từ trang {start} (đã có {len(rows)} SP)")

  empty = 0
  for page in range(start, MAX_PAGE + 1):
    driver = CURRENT["driver"]
    print(f"--> Trang danh sách {page}/{MAX_PAGE}")
    cards = None
    for attempt in range(2):
      try:
        cards = crawl_page(driver, page)
        break
      except Exception as e:
        print(f"    Lỗi trang {page} (lần {attempt + 1}): {e}")
        time.sleep(5)
    if not cards:
      print(f"    [!] Không bắt được sản phẩm ở trang {page}")
      empty += 1
      if empty >= 3:
        print("[!] 3 trang liên tiếp trống -> Dừng danh sách.")
        break
      continue

    # Lưu nguyên văn các card chưa gặp (trước khi phân tích) để có thể phân tích lại sau
    append_jsonl(
        RAW_CARDS,
        [
            {
                "page": page,
                "url": c["url"],
                "name": c["name"],
                "img": c["img"],
                "img_fallback": c["img_fallback"],
                "text": c["text"],
            }
            for c in cards
            if c["url"] not in seen
        ],
    )

    new = skip_dup = skip_name = skip_price = 0
    page_rows = []
    for raw in cards:
      item = parse_card(raw)
      if raw["url"] in seen or item["product_id"] in seen_ids:
        skip_dup += 1
        continue
      if not item["product_name"]:
        skip_name += 1
        continue
      if item["price"] is None:
        skip_price += 1
        continue
      item["page"] = page
      rows.append(item)
      page_rows.append(item)
      seen.add(raw["url"])
      seen_ids.add(item["product_id"])
      new += 1
    print(f"[✓] +{new} mới | Tổng tích lũy: {len(rows)}")
    print(
        f"    (tìm thấy {len(cards)} card; bỏ: trùng {skip_dup},"
        f" thiếu tên {skip_name}, thiếu giá {skip_price})"
    )
    if new == 0 and (skip_name + skip_price) > 0:
      print("    [!] Mẫu text card đầu:", cards[0]["text"].replace("\n", " | ")[:200])
      with open(
          os.path.join(OUTPUT_DIR, f"debug_list_page{page}.html"),
          "w",
          encoding="utf-8",
      ) as f:
        f.write(driver.page_source)
    empty = 0 if new > 0 else empty + 1
    if DETAIL_AFTER_EACH_PAGE and page_rows:
      save(rows)  # lưu danh sách trước, rồi mới mở trang chi tiết
      run_details(driver, page_rows, rows)
    if empty >= 3:
      print("[!] 3 trang liên tiếp không có sản phẩm mới -> Dừng danh sách.")
      break
    if page % 3 == 0:
      save(rows)
    time.sleep(random.uniform(1, 3))
  save(rows)
  return rows


# TRÌNH DUYỆT
CURRENT = {"driver": None}  # trình duyệt đang dùng (có thể được mở lại nếu nghi bị chặn)


def make_driver():
  opts = Options()
  if HEADLESS:
    opts.add_argument("--headless=new")
  opts.add_argument("--disable-gpu")
  opts.add_argument("--no-sandbox")
  opts.add_argument("--window-size=1400,1000")
  opts.add_argument(
      "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
      " (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
  )
  d = webdriver.Chrome(
      service=Service(ChromeDriverManager().install()), options=opts
  )
  d.set_page_load_timeout(60)
  return d


def restart_driver(reason):
  DETAIL_STATE["restarts"] += 1
  print(
      f"    [!] {reason}\n        -> nghỉ {COOLDOWN_SECONDS}s rồi mở lại trình duyệt"
      f" (lần {DETAIL_STATE['restarts']}/{MAX_RESTARTS})"
  )
  try:
    CURRENT["driver"].quit()
  except Exception:
    pass
  time.sleep(COOLDOWN_SECONDS)
  CURRENT["driver"] = make_driver()


# LẤY CHI TIẾT (danh mục, mô tả)
DETAIL_STATE = {
    "done": 0, "blocked": False, "dumped": 0, "bad_dumped": 0,
    "restarts": 0, "cat": 0, "loaded": 0,
}


def fetch_detail(driver, r):
  driver.get(r["product_url"])
  time.sleep(random.uniform(*DETAIL_DELAY))
  info = driver.execute_script(JS_DETAIL)
  if not info["crumbs"]:
    time.sleep(3)
    info = driver.execute_script(JS_DETAIL)
  return info


def dump_html(driver, name):
  with open(os.path.join(OUTPUT_DIR, name), "w", encoding="utf-8") as f:
    f.write(driver.page_source)


def run_details(driver, targets, rows):
  """Mở trang chi tiết cho các sản phẩm chưa xong trong `targets`.
  - Trang không tải được nội dung (nghi bị chặn) KHÔNG bị đánh dấu xong; được thử lại.
  - BLOCK_STREAK_LIMIT trang liên tiếp thất bại -> nghỉ + mở lại trình duyệt.
  Trả về False nếu phải dừng sớm."""
  if DETAIL_STATE["blocked"]:
    return False
  queue = deque(r for r in targets if not r["detail_done"])
  if DETAIL_LIMIT:
    queue = deque(list(queue)[: max(0, DETAIL_LIMIT - DETAIL_STATE["done"])])
  total = len(queue)
  if not total:
    return True
  print(f"[Chi tiết] Mở {total} trang chi tiết...")
  tries, srcs = Counter(), Counter()
  got_cat = got_desc = n = streak = 0
  t0 = time.time()
  warned_layout = False
  while queue:
    r = queue.popleft()
    n += 1
    loaded = False
    try:
      info = fetch_detail(CURRENT["driver"], r)
      diag = info.get("diag") or {}
      loaded = bool(info["crumbs"]) or bool(diag.get("h1"))
      append_jsonl(
          RAW_DETAIL,
          [{
              "url": r["product_url"],
              "loaded": loaded,
              "title": diag.get("title", ""),
              "h1": diag.get("h1", ""),
              **{k: info.get(k) for k in (
                  "crumbs", "crumbs_src", "ld_image", "sku", "barcode",
                  "rating_value", "review_count", "description", "ingredients",
                  "usage", "specs", "qa_count", "gallery", "og", "meta_desc")},
          }],
      )
      if DETAIL_STATE["dumped"] < 3:  # chẩn đoán 3 sản phẩm đầu của lần chạy
        DETAIL_STATE["dumped"] += 1
        append_jsonl(
            DIAG_DETAIL,
            [{"url": r["product_url"], "crumbs": info["crumbs"],
              "crumbs_src": info["crumbs_src"], "diag": diag}],
        )
        dump_html(CURRENT["driver"], f"debug_detail_{DETAIL_STATE['dumped']}.html")
      if not loaded and DETAIL_STATE["bad_dumped"] < 2:  # lưu trang lỗi để xem có bị chặn không?
        DETAIL_STATE["bad_dumped"] += 1
        dump_html(CURRENT["driver"], f"debug_blocked_{DETAIL_STATE['bad_dumped']}.html")
        print(f"    [!] Trang không tải được nội dung: {r['product_url']}"
              f" (title='{diag.get('title', '')[:60]}') -> lưu debug_blocked_*.html")
      if loaded and not any(diag.get("has_sections") or [True]) and not warned_layout:
        warned_layout = True
        print("    [!] Trang chi tiết không có các khối mô tả/thông số/thành phần: "
              "giao diện có thể đã đổi. Gửi debug_detail_1.html để chỉnh.")
      ok_cat = apply_detail(r, info)
      got_cat += ok_cat
      got_desc += bool(info.get("description"))
      DETAIL_STATE["cat"] += ok_cat
      DETAIL_STATE["loaded"] += loaded
      srcs[info["crumbs_src"] or "none"] += 1
    except Exception as e:
      print(f"    Lỗi chi tiết {r['product_url']}: {e!r}")
    DETAIL_STATE["done"] += 1

    if loaded:
      streak = 0
    else:
      streak += 1
      tries[r["product_url"]] += 1
      if tries[r["product_url"]] < 2:
        queue.append(r)  # xếp lại cuối hàng để thử lần nữa
        total += 1
    if n % 10 == 0:
      per = (time.time() - t0) / n
      print(f"[Chi tiết {n}/{total}] danh mục: {got_cat} | mô tả: {got_desc}"
            f" | ~{per:.1f}s/sp, còn ~{per * len(queue) / 60:.0f} phút")
    if n % 20 == 0:
      save(rows)

    # (a) Trang tải được nhưng không có danh mục -> nhiều khả năng giao diện đã đổi
    if (DETAIL_STATE["done"] == FAIL_FAST_AFTER and DETAIL_STATE["cat"] == 0
        and DETAIL_STATE["loaded"] >= 3):
      print(
          f"\n[!] {FAIL_FAST_AFTER} sản phẩm đầu tải được nhưng KHÔNG có danh mục -> dừng."
          f"\n    Gửi các file trong {OUTPUT_DIR}: debug_detail_diag.jsonl, debug_detail_1.html"
          "\n    (sau khi chỉnh: python crawl_hasaki_final_v4.py --detail-only)"
      )
      DETAIL_STATE["blocked"] = True
      break
    # (b) Nhiều trang liên tiếp không tải được nội dung -> nghi bị chặn: nghỉ + mở lại trình duyệt
    if streak >= BLOCK_STREAK_LIMIT:
      if DETAIL_STATE["restarts"] >= MAX_RESTARTS:
        print("\n[!] Đã mở lại trình duyệt quá nhiều lần mà vẫn bị chặn -> dừng."
              "\n    Đợi một lúc (vài giờ) rồi chạy: python crawl_hasaki_final_v4.py --retry-missing")
        DETAIL_STATE["blocked"] = True
        break
      restart_driver(f"{streak} trang chi tiết liên tiếp không tải được nội dung (nghi bị chặn)")
      streak = 0

  print(f"    Tổng kết: danh mục {got_cat}/{total} | mô tả {got_desc}/{total}")
  save(rows)
  return not DETAIL_STATE["blocked"]


# DỰNG LẠI TỪ FILE THÔ (không cần trình duyệt)
def rebuild_from_raw():
  """Chạy: python crawl_hasaki_final_v4.py --rebuild
  Dùng khi sửa logic phân tích (parse_card, regex...) mà không muốn crawl lại."""
  cards = {}
  for rec in read_jsonl(RAW_CARDS):
    cards[rec["url"]] = rec  # nếu trùng, giữ bản ghi mới nhất
  rows, seen_ids = [], set()
  for url, rec in cards.items():
    item = parse_card({
        "url": url,
        "name": rec["name"],
        "img": rec["img"],
        "img_fallback": rec["img_fallback"],
        "text": rec["text"],
    })
    if (
        not item["product_name"]
        or item["price"] is None
        or item["product_id"] in seen_ids
    ):
      continue
    item["page"] = rec["page"]
    rows.append(item)
    seen_ids.add(item["product_id"])
  by_url = {r["product_url"]: r for r in rows}
  for rec in read_jsonl(RAW_DETAIL):
    r = by_url.get(rec["url"])
    if r:
      apply_detail(r, rec)
  print(f"[*] Dựng lại {len(rows)} sản phẩm từ {RAW_CARDS}")
  report(save(rows))


def report(df):
  print("\nBÁO CÁO CHẤT LƯỢNG DỮ LIỆU HASAKI")
  print("Tổng số dòng          :", len(df))
  print("Trùng product_id      :", df["product_id"].duplicated().sum())
  print("Trùng product_url     :", df["product_url"].duplicated().sum())
  print("price > original_price:", (df["price"] > df["original_price"]).sum())
  print("Chi tiết đã xong      :", int(df["detail_done"].sum()), "/", len(df))
  print("\nTỷ lệ có dữ liệu theo cột (rating thiếu = chưa có đánh giá; ingredients thiếu = combo/không công bố):")
  for c in ["category_leaf", "description", "ingredients", "usage", "skin_type",
            "volume", "origin", "barcode", "qa_count", "image_url", "rating"]:
    k = int(df[c].notna().sum())
    print(f"  {c:14s} {k:5d}/{len(df)}  ({k / max(1, len(df)):.0%})")
  if df["category_leaf"].notna().any():
    print("\nTop danh mục lá (category_leaf):")
    print(df["category_leaf"].value_counts().head(10).to_string())
  print(f"\nĐã lưu vào thư mục {OUTPUT_DIR}:")
  print(f"     - Đầy đủ : {OUTPUT_CSV}  |  {OUTPUT_XLSX}")
  print(f"     - Bản gọn: {SLIM_CSV}")


def main():
  if "--rebuild" in sys.argv:
    rebuild_from_raw()
    return

  detail_mode = "--detail-only" in sys.argv or "--retry-missing" in sys.argv
  rows = load_rows() if (RESUME or detail_mode) else []
  if rows:
    print(f"[*] Chạy tiếp: Đã có sẵn {len(rows)} sản phẩm trong {OUTPUT_CSV}")
  if "--retry-missing" in sys.argv:
    # Đưa các dòng thiếu danh mục / mô tả / ảnh về trạng thái "chưa làm" để lấy lại
    redo = [
        r for r in rows
        if not r["category_leaf"] or not r["description"] or not r["image_url"]
    ]
    for r in redo:
      r["detail_done"] = False
    print(f"[*] --retry-missing: lấy lại {len(redo)} sản phẩm thiếu danh mục/mô tả/ảnh")

  CURRENT["driver"] = make_driver()
  try:
    if detail_mode:  # chỉ lấy danh mục/mô tả cho các dòng đã có, không cào lại danh sách
      DETAIL_STATE["blocked"] = False
      run_details(CURRENT["driver"], rows, rows)
    else:
      rows = phase1_list(CURRENT["driver"], rows)
      if rows and not DETAIL_AFTER_EACH_PAGE:
        run_details(CURRENT["driver"], rows, rows)
  finally:
    try:
      CURRENT["driver"].quit()
    except Exception:
      pass
    if rows:
      report(save(rows))


if __name__ == "__main__":
  main()