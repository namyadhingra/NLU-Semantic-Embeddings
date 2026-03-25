"""
download.py
Reads urls.txt, downloads PDFs and scrapes web pages,
and saves extracted text to corpus/raw/
"""

import os, time, requests
from bs4 import BeautifulSoup
import fitz  # PyMuPDF

os.makedirs("pdfs", exist_ok=True)
os.makedirs("corpus/raw", exist_ok=True)

def scrape_web(url):
    soup = BeautifulSoup(requests.get(url, timeout=30).text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())

def extract_pdf(url):
    pdf_path = os.path.join("pdfs", url.split("/")[-1]) 
    #os.path.join - joins the path of the folder and name of file to create a complete path to save the file
    #url.split("/")[-1] - takes the last part of the url which is the name of the pdf file

    with open(pdf_path, "wb") as f: 
        f.write(requests.get(url, timeout=30).content) #requests.get - sends a GET request to the specified URL and returns the response object
        # the content attribute of response object contains the RAW BYTES of the PDF file
        #which are then written to a local file- binary mode ("wb" 
    doc = fitz.open(pdf_path)
    return "\n".join(page.get_text() for page in doc)

with open("urls.txt") as f:
    entries = [l.strip().split(", ", 2) for l in f if l.strip() and not l.startswith("category")]

success, failed, skipped = 0, 0, 0

for i, (category, url_type, url) in enumerate(entries, 1):
    print(f"[{i:02d}] {category} | {url_type} | {url[:60]}...")

    # skip internal campus IPs
    if url.startswith("http://172."):
        print("     Skipped (internal IP)\n")
        skipped += 1
        continue

    try:
        text = extract_pdf(url) if url_type == "pdf" else scrape_web(url)
        out_path = f"corpus/raw/{i:03d}_{category}.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"     Saved → {out_path}\n")
        success += 1
    except Exception as e:
        print(f"     Failed: {e}\n")
        failed += 1

    time.sleep(1)

print(f"Done. Success: {success} | Failed: {failed} | Skipped: {skipped}")