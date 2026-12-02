---
title: "Granite Docling V2: Convert PDFs to Markdown for RAG (2026)"
description: "Run IBM Granite Docling V2 to turn PDF pages into clean Markdown for RAG. Covers DocLang, setup with Transformers, vLLM serving and common mistakes."
date: "2026-12-02"
updatedAt: "2026-12-02"
slug: "granite-docling-pdf-to-markdown"
author: "Mamta Chauhan"
authorTitle: "Content Creator and AI Enthusiast"
level: "intermediate"
time: "13 min"
stack: ["Python", "Transformers", "vLLM", "docling-core", "pypdfium2"]
keywords: ["granite docling", "granite docling v2", "pdf to markdown for rag", "convert pdf to markdown python", "doclang format", "document parsing vision language model", "pdf table extraction llm", "docling tutorial"]
sources: ["https://huggingface.co/blog/ibm-granite/granite-docling-v2-compact-vision-language-models", "https://huggingface.co/ibm-granite/granite-docling-v2-2b", "https://huggingface.co/ibm-granite/granite-docling-v2-500m"]
---

# Granite Docling V2: Convert PDFs to Markdown for RAG

Your RAG pipeline answers questions about the prose in a PDF well, then falls apart on the one question that matters: the number in row 7 of a table. You look at what the retriever returned and see the cause. The PDF extractor flattened the table into a run of numbers with no column headers, merged two columns of text into nonsense, and turned the formula into `x 2 + y`.

Retrieval cannot find what parsing destroyed. Document conversion is the first stage of every RAG system, and it is usually the weakest one.

IBM released Granite Docling V2 on November 30, 2026: two small open models, at 2B and 500M parameters, that read a page image and write out its structure. This guide explains what changed, how this kind of model works, and how to turn a PDF into Markdown you can chunk and embed.

---

## What Changed

According to the [Hugging Face announcement](https://huggingface.co/blog/ibm-granite/granite-docling-v2-compact-vision-language-models) and the model cards, here is what is new:

- **Two open models.** [`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b) and [`ibm-granite/granite-docling-v2-500m`](https://huggingface.co/ibm-granite/granite-docling-v2-500m), both Apache 2.0. The 2B card lists 2.2B parameters (2.68B including the multi-token-prediction heads). The 500M card lists 0.54B (0.58B with those heads).
- **New output format.** The models write **DocLang**, which the cards describe as the successor to DocTags, the format used by the earlier `granite-docling-258M`. Every element carries a type, a bounding box and its content. Tables keep their merged cells, formulas come out as LaTeX, and picture captions are kept.
- **Large accuracy jump.** The model cards report edit distance falling from 23.3% for the 258M model to 4.2% for the 2B and 6.0% for the 500M.
- **Better beyond English.** The cards report much stronger results on Chinese, Japanese, Korean, Hindi, Russian and Arabic, and on mixed Chinese and English pages. The blog also reports better handwriting recognition, though printed text is still more accurate.
- **Targeted prompts.** You can ask for only the tables, only the formulas, or text with layout.

IBM also mentions "Flash" variants. They are available in the IBM watsonx editions of Docling and are not published on the Hugging Face Hub.

### Benchmarks reported by IBM

The model cards score each model as Content 1 − NED (higher is better). The cards warn that these numbers are **not comparable with public leaderboards**: IBM converted the ground truth to DocLang and revised it by hand, and some of the benchmarks are internal.

| Benchmark | V2 2B | V2 500M | 258M (previous) |
|---|---|---|---|
| OmniDocBench 1.6 | 95.6 | 93.6 | 67.6 |
| olmOCR-Bench | 98.2 | 96.9 | 90.2 |
| MDPBench | 92.5 | 83.3 | 51.3 |
| RealDocBench | 91.3 | 87.5 | 49.0 |
| All (20,502 pages) | 95.8 | 94.0 | 76.7 |

Throughput on one H100 80GB, from the 2B card:

| Model | Pages per second |
|---|---|
| 2B with MTP speculative decoding | 10.1 |
| 2B without MTP | 6.8 |
| 500M with MTP | 18.5 |
| 500M without MTP | 14.2 |
| granite-docling-258M | 12.9 |

The practical reading: the 500M model is both faster and far more accurate than its predecessor, so try it first. Move to the 2B when your documents are complex (non-English text, dense tables, unusual layouts) and you can afford roughly half the throughput.

---

## Why PDF Parsing Is Hard

A PDF is not a document in the sense your RAG system needs. It is a set of drawing instructions: put this glyph at these coordinates, draw a line here. Nothing in the file says "this is a table header" or "this paragraph continues in the next column".

Classic extractors rebuild the structure with heuristics:

- **Text-layer extraction** reads glyphs in the order they appear in the file. That order often has nothing to do with reading order, which is how two-column papers become interleaved sentences.
- **OCR** turns pixels into characters, but on its own it does not know about structure either.
- **Layout pipelines** chain several models (layout detection, table structure, OCR, reading order). They work well, but they have many moving parts and errors compound between stages.

### How a document vision-language model works

A model like Granite Docling does the whole job in one pass:

1. The page is rendered to an image.
2. A vision encoder turns the image into tiles of visual tokens.
3. A language decoder writes the page out as structured markup, one token at a time, including location tokens for bounding boxes.

Because the decoder writes structure directly, it can emit "table, row, cell spanning two columns" in the same stream as the text. The trade-off is that it is generative: it can skip or repeat content in ways a rule-based extractor never would. That is why IBM measures it with edit distance against hand-checked ground truth, and why you should check its output on your own documents.

The 500M model adds what IBM calls a density router, which decides for each page whether to spend 64 or 256 vision tokens per tile. Sparse pages get fewer tokens, which helps explain why the smaller model is faster.

### Why the format matters for RAG

DocLang is not Markdown. It is a richer intermediate format, and the `docling-core` library converts it to Markdown, HTML or JSON. For most RAG pipelines Markdown is the right target: headings become natural chunk boundaries, and tables stay readable to both embedding models and LLMs. If you need bounding boxes for citations ("this answer came from page 4, top left"), keep the JSON export as well.

---

## Tutorial: Convert a PDF to Markdown

The model card shows how to convert a single page image. The cards say that for a PDF you render each page to an image first, for example with `pypdfium2` at 144 DPI. The script below does both and checks for the failures that matter.

### Install

```bash
# Versions from the model card (December 2026). A CUDA GPU is assumed.
pip install "transformers>=5.23.0" torch torchvision pillow docling-core pypdfium2
```

### Convert every page

```python
# transformers>=5.23.0, docling-core, pypdfium2
import sys
from pathlib import Path

import pypdfium2 as pdfium
import torch
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "ibm-granite/granite-docling-v2-2b"
MAX_NEW_TOKENS = 16384
RENDER_DPI = 144

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID, dtype=torch.bfloat16, device_map="cuda"
)


def render_pages(pdf_path: Path):
    pdf = pdfium.PdfDocument(str(pdf_path))
    if len(pdf) == 0:
        raise ValueError(f"{pdf_path} has no pages")
    for index in range(len(pdf)):
        yield index + 1, pdf[index].render(scale=RENDER_DPI / 72).to_pil().convert("RGB")


def page_to_doclang(image) -> tuple[str, bool]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "<doclang>"},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device, dtype=torch.bfloat16)

    output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    generated = output[0, inputs["input_ids"].shape[1]:]
    truncated = len(generated) >= MAX_NEW_TOKENS

    doclang = processor.decode(generated, skip_special_tokens=False)
    return doclang.removesuffix(processor.tokenizer.eos_token), truncated


def convert_pdf(pdf_path: Path) -> str:
    deserializer = DocLangDocDeserializer()
    parts, problems = [], []

    for page_number, image in render_pages(pdf_path):
        doclang, truncated = page_to_doclang(image)
        if truncated:
            problems.append(f"page {page_number}: output hit {MAX_NEW_TOKENS} tokens")

        markdown = deserializer.deserialize_str(doclang).export_to_markdown().strip()
        if not markdown:
            problems.append(f"page {page_number}: no content extracted")

        parts.append(f"<!-- page {page_number} -->\n\n{markdown}")

    for problem in problems:
        print(f"WARNING {pdf_path.name} {problem}", file=sys.stderr)

    return "\n\n".join(parts)


if __name__ == "__main__":
    source = Path(sys.argv[1])
    target = source.with_suffix(".md")
    target.write_text(convert_pdf(source), encoding="utf-8")
    print(f"Wrote {target}")
```

Run it with `python convert.py report.pdf`.

### Using the 500M model

The 500M model is not a drop-in swap. Its card adds a density-router step: the router scores each page from its vision features and decides whether to read it at 64 tokens per tile or re-encode it at 256 for dense pages. If you only change `MODEL_ID`, every page is read at the default route and dense pages lose detail.

Set `MODEL_ID = "ibm-granite/granite-docling-v2-500m"` and replace the `inputs = processor.apply_chat_template(...)` block in `page_to_doclang` with this, following the 500M card:

```python
def prepare_inputs(messages, fine_route=False):
    return processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"fine_route": fine_route},
    ).to(model.device, dtype=torch.bfloat16)

inputs = prepare_inputs(messages)
if model.model.predict_fine_route(inputs["pixel_values"], inputs["pixel_attention_mask"])[0]:
    inputs = prepare_inputs(messages, fine_route=True)
```

Generation and decoding stay the same. The card notes that the routing decision costs one pass of the vision encoder, and that for batched generation you should group pages by route.

A few points about the code:

- **`skip_special_tokens=False` is required.** The card marks this as important: DocLang tags and location tokens are special tokens, so the default decoding strips out the structure you want.
- **Truncation is checked, not assumed away.** If a page produces 16,384 tokens, the output was probably cut off and the deserialized page will be incomplete. The script warns instead of silently saving half a page.
- **Empty pages are reported.** A blank page is fine. A page full of text that comes back empty is a parsing failure you want to see before it reaches your index.
- **Page markers are kept.** The `<!-- page N -->` comments let you attach page numbers to chunks later, which you need for citations.

### Chunk on headings

Once you have Markdown, split on headings so each chunk is one coherent section, then fall back to size-based splitting for long sections. This plain-Python version has no extra dependencies, and it keeps every table in one chunk, even when the table is longer than `max_chars`:

```python
import re


def to_blocks(lines: list[str]) -> list[str]:
    blocks, current, in_table = [], [], False
    for line in lines:
        is_table = line.lstrip().startswith("|")
        if not line.strip() or (current and is_table != in_table):
            if current:
                blocks.append("\n".join(current))
            current = []
        if line.strip():
            current.append(line)
            in_table = is_table
    if current:
        blocks.append("\n".join(current))
    return blocks


def split_by_headings(markdown: str, max_chars: int = 2000) -> list[dict]:
    chunks, page, heading, lines = [], None, "", []

    def emit(text: str):
        if text.strip():
            chunks.append({"page": page, "heading": heading, "text": text.strip()})

    def flush():
        current = ""
        for block in to_blocks(lines):
            if current and len(current) + len(block) + 2 > max_chars:
                emit(current)
                current = ""
            if block.lstrip().startswith("|") or len(block) <= max_chars:
                current = f"{current}\n\n{block}" if current else block
            else:
                emit(current)
                pieces = [block[i:i + max_chars] for i in range(0, len(block), max_chars)]
                for piece in pieces[:-1]:
                    emit(piece)
                current = pieces[-1]
        emit(current)
        lines.clear()

    for line in markdown.splitlines():
        page_marker = re.match(r"<!-- page (\d+) -->", line)
        if page_marker:
            flush()
            page = int(page_marker.group(1))
        elif line.startswith("#"):
            flush()
            heading = line.lstrip("#").strip()
            lines.extend([line, ""])
        else:
            lines.append(line)
    flush()
    return chunks
```

Paragraphs are grouped up to `max_chars`, and only a single paragraph longer than that is cut by size. Tables are never cut. The fallback is deliberately simple. For overlap, semantic splitting and how to choose a chunk size, see [document chunking strategies for RAG](/blog/document-chunking-strategies/). One rule applies whatever splitter you use: **never split inside a Markdown table**. A table cut in half loses its header row, and the second half becomes numbers without meaning.

### Serving at scale with vLLM

For batch jobs, the card shows serving the model with vLLM and its multi-token-prediction heads for speculative decoding:

```bash
# Per the model card, this needs a vLLM nightly build with transformers==5.23.0
pip install -U vllm --pre "transformers==5.23.0" \
  --extra-index-url https://wheels.vllm.ai/nightly

vllm serve ibm-granite/granite-docling-v2-2b \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
```

For the 500M model, the card adds `--gpu-memory-utilization 0.8` and `--trust-request-mm-kwargs`, because the density router sends its per-page choice along with the request. On Apple Silicon, the card documents an MLX route and says the bfloat16 checkpoint needs about 6 GB of memory.

---

## Common Mistakes

**1. Decoding with the default settings.** `skip_special_tokens=True` (the usual default) removes the DocLang structure. You get garbled text, or nothing the deserializer can parse.

**2. Sending the PDF instead of page images.** The model reads images. Render each page first. A very low render resolution will hurt small fonts and table borders, so start from the 144 DPI the card suggests.

**3. Trusting the benchmark table for your documents.** IBM says its own scores are not comparable with public leaderboards. Hand-check 20 to 30 pages that represent your corpus, especially tables, before you convert a million.

**4. Throwing away layout data you will need later.** If your product shows citations or highlights source passages, save the JSON export (`save_as_json`) next to the Markdown. Running the model again later costs far more than storing one extra file.

**5. Picking the 2B model by default.** The 500M model converts pages more than twice as fast as the 2B without MTP (14.2 against 6.8 pages per second on IBM hardware), and its scores are close on most benchmarks. Start small, and switch where the quality gap shows up in your evaluation.

**6. Ignoring truncation and empty output.** Generative parsers fail differently from rule-based ones. Log every page that hits the token limit or comes back empty, and review those pages.

---

## Best Practices

- **Evaluate parsing separately from retrieval.** If answers are wrong, check the Markdown for the source page before you tune embeddings. See [how to evaluate RAG systems](/blog/rag-evaluation/) for setting up that pipeline.
- **Convert once, index many times.** Store the converted Markdown and JSON with a hash of the source PDF and the model ID. Re-chunking and re-embedding are cheap, so do not run conversion again for them.
- **Store page numbers as chunk metadata.** Users trust answers they can verify.
- **Route by document type.** Born-digital text PDFs with simple layouts may not need a vision model at all. Use the model for scans, tables, formulas and complex layouts, where it pays off.

---

## FAQ

### What is Granite Docling V2?

It is a pair of open vision-language models from IBM, at 2B and 500M parameters, that convert a document page image into DocLang, a structured format that records each element's type, position and content. Both are Apache 2.0 licensed and were announced on November 30, 2026.

### What is DocLang?

DocLang is the markup format the V2 models write. The model cards describe it as the successor to DocTags. It keeps tables (including merged cells), LaTeX formulas, captions and bounding boxes, and the `docling-core` library converts it to Markdown, HTML or JSON.

### Should I use the 2B or the 500M model?

Start with the 500M. It is faster than both the 2B and the old 258M model, and it scores close to the 2B on most of IBM's benchmarks. Use the 2B where the gap shows up, which IBM's numbers suggest is most likely on multilingual and real-world scanned documents.

### Do I need a GPU?

The Transformers example in the model card targets a CUDA GPU in bfloat16, and the card does not give a minimum VRAM figure. On Apple Silicon, the MLX route is documented at about 6 GB for bfloat16 and about 4 GB for an 8-bit copy.

### How is this different from the docling Python library?

Docling is IBM's open-source document conversion project, and `docling-core` is its data model and export layer. Granite Docling V2 is a model. The model cards show the model with Transformers, vLLM and MLX, plus `docling-core` for export. They do not document using V2 through the `docling` package converter, so check the [Docling repository](https://github.com/docling-project/docling) for current support.

### Can it handle scanned documents and handwriting?

It reads page images, so scans work the same way as rendered PDFs. IBM reports much better handwriting recognition than the 258M model but says printed text remains more accurate. Test it on samples of your own handwritten content.

### Is the output ready to embed directly?

Almost. Convert to Markdown, split on headings, keep tables whole and attach page numbers as metadata. Then embed as usual. [Production RAG](/blog/production-rag/) covers the rest of the pipeline.

---

## Key Takeaways

- Parsing quality limits retrieval quality: a table flattened at conversion time cannot be retrieved correctly later.
- Granite Docling V2 is a pair of open (Apache 2.0) models, at 2B and 500M parameters, that convert page images to DocLang in a single pass.
- IBM reports large gains over the 258M model, but says its scores are not comparable with public leaderboards, so evaluate on your own documents.
- Render PDFs to page images, decode with `skip_special_tokens=False`, and export to Markdown with `docling-core`.
- Check every page for truncation and empty output, keep page numbers, and never split chunks inside a table.

---

## What to Learn Next

- [Build a RAG App](/blog/build-rag-app/): put converted documents into a working retrieval pipeline
- [Document Chunking Strategies](/blog/document-chunking-strategies/): choose how to split the Markdown you produced
- [Multi-Document RAG](/blog/multi-document-rag/): handle many PDFs with metadata filtering
- [RAG Evaluation](/blog/rag-evaluation/): measure whether better parsing improved your answers
- [Run LLMs Locally](/blog/run-llms-locally/): keep the rest of your document pipeline on your own hardware
