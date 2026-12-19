# Shared fakes for posts that call OpenAI. Run by a stub via exec(open(stubs_dir + "/_fakes.py").read()).
import itertools, os, sys, types
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage


def _write_pdf(path, pages):
    n = len(pages)
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            ("<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join(f"{3 + i * 2} 0 R" for i in range(n)), n)).encode()]
    for i, text in enumerate(pages):
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + i * 2} 0 R /Resources << /Font << /F1 {3 + n * 2} 0 R >> >> >>".encode())
        stream = f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode()
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out, offsets = b"%PDF-1.4\n", []
    for i, obj in enumerate(objs):
        offsets.append(len(out))
        out += f"{i + 1} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    with open(path, "wb") as fh:
        fh.write(out)


os.makedirs("docs", exist_ok=True)
_write_pdf("docs/employee-handbook.pdf", [
    "Full-time employees receive 20 days of paid vacation per year. " * 6,
    "Part-time staff accrue vacation pro rata. " * 6,
    "Expenses over 500 dollars need manager approval. " * 6,
])


class _FakeOpenAIEmbeddings(DeterministicFakeEmbedding):
    def __init__(self, model=None, **kwargs):
        super().__init__(size=64)


def _fake_chat_openai(model=None, temperature=0, **kwargs):
    return GenericFakeChatModel(messages=itertools.cycle([AIMessage(content="Twenty days of paid vacation.")]))


_module = types.ModuleType("langchain_openai")
_module.OpenAIEmbeddings = _FakeOpenAIEmbeddings
_module.ChatOpenAI = _fake_chat_openai
sys.modules["langchain_openai"] = _module
