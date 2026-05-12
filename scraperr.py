import requests
import time
import xml.etree.ElementTree as ET
from bs4 import BeautifulSoup
import pdfplumber
import json
import io
import os
import re

HEADERS = {
    'User-Agent': 'Academic-Research-Bot/1.0 (research@youremail.com)'
}
DELAY = 3
BASE_URL = 'https://ir.unilag.edu.ng'
API_BASE = 'https://api-ir.unilag.edu.ng'
MIN_WORDS = 15000   # Only keep substantial academic documents (theses/dissertations)
MIN_CHUNKS = 20     # Must yield at least 20 quality chunks after filtering

# ─── PATHS (Railway persistent volume mounted at /data) ───────────────────────
DATA_DIR = os.environ.get('DATA_DIR', '/data')
os.makedirs(DATA_DIR, exist_ok=True)
CHECKPOINT_FILE = os.path.join(DATA_DIR, 'scraped_checkpoint.json')
OUTPUT_FILE = os.path.join(DATA_DIR, 'scraped_documents_v3.json')


# ─── STEP 1: GET ALL ITEM URLs FROM SITEMAP ───────────────────────────────────

def get_all_item_urls():
    print("Fetching sitemap...")
    r = requests.get(f'{BASE_URL}/sitemap_index.xml', headers=HEADERS)
    time.sleep(DELAY)

    root = ET.fromstring(r.content)
    ns = {'sm': 'http://www.sitemaps.org/schemas/sitemap/0.9'}
    child_sitemaps = [loc.text for loc in root.findall('.//sm:loc', ns)]
    print(f"Found {len(child_sitemaps)} child sitemap(s)")

    item_urls = []
    for sitemap_url in child_sitemaps:
        print(f"Fetching: {sitemap_url}")
        r2 = requests.get(sitemap_url, headers=HEADERS)
        time.sleep(DELAY)
        root2 = ET.fromstring(r2.content)
        for loc in root2.findall('.//sm:loc', ns):
            url = loc.text
            if '/items/' in url:
                item_urls.append(url)

    print(f"Total item URLs: {len(item_urls)}")
    return item_urls


# ─── STEP 2: GET PDF URL FROM ITEM PAGE ───────────────────────────────────────

def get_pdf_url(item_url):
    """Extract bitstream UUID from HTML page, build correct API content URL."""
    r = requests.get(item_url, headers=HEADERS, timeout=30)
    time.sleep(DELAY)
    soup = BeautifulSoup(r.content, 'lxml')

    for a in soup.find_all('a', href=True):
        href = a['href']
        if 'bitstreams' in href and 'download' in href:
            parts = href.split('/')
            try:
                idx = parts.index('bitstreams')
                uuid = parts[idx + 1]
                return f'{API_BASE}/server/api/core/bitstreams/{uuid}/content'
            except (ValueError, IndexError):
                continue
    return None


# ─── STEP 3: SCAN DETECTOR ────────────────────────────────────────────────────

def is_scanned_pdf(pdf_content):
    """Returns True if PDF is image-based (scanned), False if text-based."""
    with pdfplumber.open(io.BytesIO(pdf_content)) as pdf:
        sample_pages = min(5, len(pdf.pages))
        text_found = 0
        for i in range(sample_pages):
            text = pdf.pages[i].extract_text()
            if text and len(text.strip()) > 50:
                text_found += 1
        return text_found < (sample_pages / 2)


# ─── STEP 4: GARBLED TEXT DETECTOR ───────────────────────────────────────────

def is_garbled(text):
    """Detect OCR garbage: high ratio of non-ASCII or low ratio of real words."""
    if not text:
        return True

    total_chars = len(text)
    if total_chars == 0:
        return True

    # Count non-ASCII and control characters
    unusual = sum(
        1 for c in text
        if ord(c) > 127 or (ord(c) < 32 and c not in '\n\t')
    )
    if unusual / total_chars > 0.15:
        return True

    # Count recognisable word-like tokens (3+ alpha chars)
    words = re.findall(r'[a-zA-Z]{3,}', text)
    total_tokens = len(text.split())
    if total_tokens == 0:
        return True
    if len(words) / total_tokens < 0.50:
        return True

    return False


# ─── STEP 5: PARAGRAPH CLASSIFIER ────────────────────────────────────────────

def classify_paragraph(text):
    """
    Returns 'PROSE' or 'SKIP'.
    Only genuine academic prose paragraphs return 'PROSE'.
    Everything else — headings, front matter, back matter,
    tables, references, code, equations — returns 'SKIP'.
    """
    text = text.strip()
    if not text:
        return 'SKIP'

    words = text.split()
    word_count = len(words)
    text_lower = text.lower()
    lines = [l.strip() for l in text.split('\n') if l.strip()]

    # ── Too short ──────────────────────────────────────────────────────────────
    if word_count < 40:
        return 'SKIP'

    # ── Garbled / encoding corruption ─────────────────────────────────────────
    if is_garbled(text):
        return 'SKIP'

    # ── Approval / signature pages ────────────────────────────────────────────
    approval_signals = [
        bool(re.search(r'\(SUPERVISOR\)', text, re.IGNORECASE)),
        bool(re.search(r'HEAD OF DEPARTMENT', text, re.IGNORECASE)),
        bool(re.search(r'SCHOOL OF POST.?GRADUATE', text, re.IGNORECASE)),
        bool(re.search(r'EXTERNAL EXAMINER', text, re.IGNORECASE)),
        bool(re.search(r'DEAN,?\s+FACULTY', text, re.IGNORECASE)),
        bool(re.search(r'_{4,}.*DATE', text)),
        bool(re.search(r'DATE\s*_{4,}', text)),
        bool(re.search(
            r'(this\s+(research|thesis|work|dissertation)\s+has\s+been\s+approved)',
            text_lower
        )),
    ]
    if sum(approval_signals) >= 2:
        return 'SKIP'

    # ── Acknowledgements (with OR without heading) ────────────────────────────
    strong_ack_signals = [
        'i am deeply grateful', 'i am sincerely grateful',
        'i am profoundly grateful', 'my profound gratitude',
        'my deepest gratitude', 'my sincere gratitude',
        'i wish to express my sincere', 'i would like to express my gratitude',
        'i thank god almighty', 'i give glory to god',
        'all glory to god', 'all glory to the lord',
        'i am forever indebted', 'words cannot express my gratitude',
        'this work would not have been possible without',
    ]
    if any(sig in text_lower for sig in strong_ack_signals):
        return 'SKIP'

    weak_ack_signals = [
        'acknowledgement', 'acknowledgment',
        'i am grateful', 'i would like to thank',
        'i would like to acknowledge',
        'i remain grateful', 'i am indebted',
        'special thanks to', 'special appreciation',
        'i am thankful', 'i am particularly grateful',
        'my appreciation goes', 'appreciation goes to',
        'supervisor for his', 'supervisor for her',
        'supervisor whose', 'project supervisor',
        'words of encouragement', 'immeasurable support',
    ]
    weak_hits = sum(1 for sig in weak_ack_signals if sig in text_lower)
    if weak_hits >= 2:
        return 'SKIP'

    # ── Dedication ────────────────────────────────────────────────────────────
    dedication_signals = [
        'this work is dedicated', 'this thesis is dedicated',
        'this dissertation is dedicated', 'dedicated to the memory',
        'dedicated to my', 'i dedicate this',
    ]
    if any(sig in text_lower for sig in dedication_signals):
        return 'SKIP'
    if word_count < 80 and 'dedicated to' in text_lower:
        return 'SKIP'

    # ── Title / submission / certification pages ───────────────────────────────
    title_page_signals = [
        'in partial fulfilment', 'in partial fulfillment',
        'submitted to the school', 'submitted to the department',
        'submitted to the faculty', 'submitted in partial',
        'being a thesis', 'being a dissertation', 'being a project',
        'bachelor of science', 'bachelor of arts', 'bachelor of engineering',
        'master of science', 'master of arts', 'master of business',
        'doctor of philosophy', 'doctor of medicine',
        'in partial requirement', 'award of the degree',
        'matric. no', 'matric no', 'matriculation number',
        'supervisor:', 'head of department:', 'external examiner:',
        'this is to certify', 'this thesis has been approved',
        'approved by', '___________', '- - - - -',
    ]
    title_hits = sum(1 for sig in title_page_signals if sig in text_lower)
    if title_hits >= 2:
        return 'SKIP'

    # ── Table of contents ─────────────────────────────────────────────────────
    lines_ending_numbers = sum(1 for l in lines if l and l[-1].isdigit())
    if len(lines) > 3 and (lines_ending_numbers / len(lines)) > 0.5:
        return 'SKIP'

    roman_endings = sum(
        1 for l in lines
        if re.search(r'\b(i{1,3}|iv|v|vi{0,3}|ix|x{1,3})\s*$', l.lower())
    )
    if len(lines) > 3 and (roman_endings / len(lines)) > 0.4:
        return 'SKIP'

    if text.count('...') > 2 or text.count('……') > 2 or text.count('…') > 4:
        return 'SKIP'

    # ── List of tables / figures / abbreviations ───────────────────────────────
    front_matter_signals = [
        'list of tables', 'list of figures', 'list of plates',
        'list of appendices', 'list of abbreviations', 'list of acronyms',
        'table of contents',
    ]
    if any(sig in text_lower[:150] for sig in front_matter_signals):
        return 'SKIP'

    table_line_count = sum(
        1 for l in lines
        if re.match(r'^(table|figure|plate|fig\.?|appendix)\s+\d+', l.lower())
    )
    if len(lines) > 3 and (table_line_count / len(lines)) > 0.4:
        return 'SKIP'

    # ── Statistical results tables ─────────────────────────────────────────────
    numeric_heavy_lines = sum(
        1 for l in lines if len(re.findall(r'\d+\.?\d*', l)) > 4
    )
    if len(lines) > 3 and (numeric_heavy_lines / len(lines)) > 0.5:
        return 'SKIP'

    stat_signals = [
        'r squared', 'p value', 'p < 0', 'p> 0', 'f value', 'df ',
        'mean square', 'sum of squares', 'std. dev', 's.d', 'cronbach',
        'coefficient', 'anova', 'ancova', 'manova', 't-test', 'chi-square',
    ]
    stat_hits = sum(1 for sig in stat_signals if sig in text_lower)
    if stat_hits >= 3 and numeric_heavy_lines > 2:
        return 'SKIP'

    # ── Reference lists ───────────────────────────────────────────────────────
    reference_signals = [
        'doi.org', 'doi:', 'retrieved from', 'http://', 'https://',
        'journal of', 'pp.', '(eds.)', 'vol.', 'ed.)', 'eds.)',
        'available at:', 'accessed on', 'accessed:',
    ]
    ref_hits = sum(1 for sig in reference_signals if sig in text_lower)

    ref_line_count = sum(
        1 for l in lines
        if re.match(r'^[A-Z][a-z]+,?\s+[A-Z]', l) and re.search(r'\(\d{4}\)', l)
    )
    if ref_hits >= 3 or (len(lines) > 0 and ref_line_count / len(lines) > 0.4):
        return 'SKIP'

    # ── Appendix / questionnaire ───────────────────────────────────────────────
    appendix_signals = [
        'appendix', 's/n items', 'section a:', 'section b:',
        'instruction:', 'instructions to respondents',
        'please tick', 'please indicate', 'kindly indicate',
        'strongly agree', 'strongly disagree',
    ]
    if sum(1 for sig in appendix_signals if sig in text_lower[:300]) >= 2:
        return 'SKIP'

    # ── Biographical / ceremonial prose ───────────────────────────────────────
    bio_signals = [
        'she was born', 'he was born', 'born on the',
        'her hobbies include', 'his hobbies include',
        'is blessed with', 'vice-chancellor',
        'inaugural lecture', 'opening address',
        'closing address', 'convocation',
    ]
    if sum(1 for sig in bio_signals if sig in text_lower) >= 2:
        return 'SKIP'

    # ── Herbarium / specimen data ──────────────────────────────────────────────
    specimen_lines = sum(
        1 for l in lines
        if re.search(r'\b(FHI|GC|IFE|UIH|LUH|IUH)\s+\d+', l)
    )
    if len(lines) > 5 and (specimen_lines / len(lines)) > 0.3:
        return 'SKIP'

    # ── Code blocks ───────────────────────────────────────────────────────────
    code_signals = [
        'def ', 'import ', 'const ', 'function(', '() =>',
        'print(', '#include', 'var ', 'int main', 'public class',
        'SELECT ', 'INSERT INTO', 'CREATE TABLE',
    ]
    if any(sig in text for sig in code_signals):
        return 'SKIP'

    # ── Dense mathematical equations ──────────────────────────────────────────
    if re.search(r'[⊕∑∫∂∆αβγδεζ]{2,}', text):
        return 'SKIP'

    # ── ALL CAPS heading ──────────────────────────────────────────────────────
    if text.isupper() and word_count < 20:
        return 'SKIP'

    return 'PROSE'


# ─── STEP 6: EXTRACT PROSE PARAGRAPHS ────────────────────────────────────────

def extract_prose_paragraphs(full_text):
    """Split on double newlines, classify, return only PROSE."""
    raw_paragraphs = [p.strip() for p in full_text.split('\n\n') if p.strip()]

    if len(raw_paragraphs) < 10:
        raw_paragraphs = [p.strip() for p in full_text.split('\n') if p.strip()]

    return [p for p in raw_paragraphs if classify_paragraph(p) == 'PROSE']


# ─── STEP 7: CHUNK PROSE INTO ~350-TOKEN GROUPS ───────────────────────────────

def chunk_prose_paragraphs(prose_paragraphs, max_words=270):
    chunks = []
    current_chunk = []
    current_word_count = 0

    for para in prose_paragraphs:
        para_words = len(para.split())

        if para_words > max_words:
            if current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = []
                current_word_count = 0
            chunks.append(para)
            continue

        if current_word_count + para_words > max_words and current_chunk:
            chunks.append(' '.join(current_chunk))
            current_chunk = [para]
            current_word_count = para_words
        else:
            current_chunk.append(para)
            current_word_count += para_words

    if current_chunk:
        chunks.append(' '.join(current_chunk))

    return chunks


# ─── STEP 8: FINAL QUALITY GATE ON CHUNKS ────────────────────────────────────

def is_quality_chunk(chunk_text):
    words = chunk_text.split()

    if len(words) < 60:
        return False

    if is_garbled(chunk_text):
        return False

    sentences = re.split(r'[.!?]+', chunk_text)
    real_sentences = [s for s in sentences if len(s.split()) >= 5]
    if len(real_sentences) < 3:
        return False

    return True


# ─── STEP 9: CLEAN RAW PAGE TEXT ─────────────────────────────────────────────

def clean_page_text(text):
    lines = text.split('\n')
    cleaned = []
    for line in lines:
        stripped = line.strip()

        if re.fullmatch(r'\d{1,4}', stripped):
            continue

        if re.fullmatch(r'(i{1,3}|iv|v|vi{0,3}|ix|x{1,4})', stripped.lower()):
            continue

        line = re.sub(r'^\s*\d{1,3}\s+(?=[A-Za-z])', '', line)

        cleaned.append(line)

    return '\n'.join(cleaned)


# ─── STEP 10: EXTRACT TEXT FROM PDF ──────────────────────────────────────────

def extract_text_from_pdf(pdf_content):
    text_pages = []
    with pdfplumber.open(io.BytesIO(pdf_content)) as pdf:
        total_pages = len(pdf.pages)
        print(f"  {total_pages} pages")
        for page in pdf.pages:
            text = page.extract_text()
            if text and len(text.strip()) > 30:
                text_pages.append(clean_page_text(text.strip()))
    return '\n\n'.join(text_pages)


# ─── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # Resume from checkpoint if scrape was interrupted
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r', encoding='utf-8') as f:
            all_documents = json.load(f)
        print(f"Resuming from checkpoint: {len(all_documents)} documents already scraped")
        scraped_urls = {doc['item_url'] for doc in all_documents}
    else:
        all_documents = []
        scraped_urls = set()

    item_urls = get_all_item_urls()
    remaining_urls = [u for u in item_urls if u not in scraped_urls]
    print(f"Remaining to scrape: {len(remaining_urls)}")

    urls_to_process = remaining_urls

    stats = {
        'total_attempted': 0,
        'no_pdf': 0,
        'http_error': 0,
        'scanned': 0,
        'no_text': 0,
        'below_word_minimum': 0,
        'too_few_prose_paragraphs': 0,
        'too_few_quality_chunks': 0,
        'success': 0,
    }

    for i, url in enumerate(urls_to_process):
        print(f"\n[{i+1}/{len(urls_to_process)}] {url}")
        stats['total_attempted'] += 1

        try:
            pdf_url = get_pdf_url(url)
            if not pdf_url:
                print("  No PDF found")
                stats['no_pdf'] += 1
                continue

            print(f"  PDF: {pdf_url}")

            r = requests.get(
                pdf_url, headers=HEADERS, timeout=60, allow_redirects=True
            )
            time.sleep(DELAY)

            if r.status_code != 200:
                print(f"  HTTP {r.status_code} — skipping")
                stats['http_error'] += 1
                continue

            if is_scanned_pdf(r.content):
                print("  Scanned PDF — skipping")
                stats['scanned'] += 1
                continue

            full_text = extract_text_from_pdf(r.content)
            if not full_text:
                print("  No text extracted")
                stats['no_text'] += 1
                continue

            total_words = len(full_text.split())
            if total_words < MIN_WORDS:
                print(f"  Below word minimum ({total_words} words < {MIN_WORDS}) — skipping")
                stats['below_word_minimum'] += 1
                continue

            prose_paragraphs = extract_prose_paragraphs(full_text)
            if len(prose_paragraphs) < 10:
                print(f"  Too few prose paragraphs ({len(prose_paragraphs)}) — skipping")
                stats['too_few_prose_paragraphs'] += 1
                continue

            raw_chunks = chunk_prose_paragraphs(prose_paragraphs)
            quality_chunks = [c for c in raw_chunks if is_quality_chunk(c)]

            if len(quality_chunks) < MIN_CHUNKS:
                print(f"  Too few quality chunks ({len(quality_chunks)}) — skipping")
                stats['too_few_quality_chunks'] += 1
                continue

            print(
                f"  {total_words:,} words → "
                f"{len(prose_paragraphs)} prose paras → "
                f"{len(raw_chunks)} chunks → "
                f"{len(quality_chunks)} quality chunks"
            )

            all_documents.append({
                'item_url': url,
                'pdf_url': pdf_url,
                'total_words': total_words,
                'prose_paragraph_count': len(prose_paragraphs),
                'chunk_count': len(quality_chunks),
                'chunks': quality_chunks,
            })

            stats['success'] += 1
            print("  SUCCESS")

        except Exception as e:
            print(f"  Unexpected error: {e}")
            continue

        # Checkpoint every 100 documents
        if len(all_documents) % 100 == 0 and len(all_documents) > 0:
            with open(CHECKPOINT_FILE, 'w', encoding='utf-8') as f:
                json.dump(all_documents, f, ensure_ascii=False, indent=2)
            print(f"  >>> Checkpoint saved: {len(all_documents)} documents")

    # Final save
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_documents, f, ensure_ascii=False, indent=2)

    total_chunks = sum(doc['chunk_count'] for doc in all_documents)
    avg_chunks = total_chunks / len(all_documents) if all_documents else 0

    print(f"\n{'='*55}")
    print(f"SCRAPE COMPLETE")
    print(f"{'='*55}")
    print(f"Attempted:              {stats['total_attempted']}")
    print(f"  No PDF found:         {stats['no_pdf']}")
    print(f"  HTTP error:           {stats['http_error']}")
    print(f"  Scanned PDF:          {stats['scanned']}")
    print(f"  No text extracted:    {stats['no_text']}")
    print(f"  Below {MIN_WORDS:,} words:     {stats['below_word_minimum']}")
    print(f"  Too few prose paras:  {stats['too_few_prose_paragraphs']}")
    print(f"  Too few chunks:       {stats['too_few_quality_chunks']}")
    print(f"  SUCCESS:              {stats['success']}")
    print(f"{'='*55}")
    print(f"Documents saved:        {len(all_documents)}")
    print(f"Total quality chunks:   {total_chunks:,}")
    print(f"Avg chunks/document:    {avg_chunks:.1f}")
    print(f"Output file:            {OUTPUT_FILE}")
    print(f"{'='*55}")

    if all_documents:
        print(f"\nSample chunk from first document:")
        print(all_documents[0]['chunks'][0][:400])

    # Keep process alive so Railway doesn't mark as crashed
    print("\nScrape finished. Process holding...")
    while True:
        time.sleep(3600)
