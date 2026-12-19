# Fakes for OpenAI and the Hugging Face cross-encoder; builds the objects from build-rag-app first.
exec(open(stubs_dir + "/_fakes.py").read())
from langchain_community.cross_encoders.base import BaseCrossEncoder
import langchain_community.cross_encoders as _ce


class _FakeCrossEncoder(BaseCrossEncoder):
    def __init__(self, model_name=None, **kwargs):
        pass

    def score(self, text_pairs):
        return [float(len(b)) for _a, b in text_pairs]


_ce.HuggingFaceCrossEncoder = _FakeCrossEncoder
prelude("build-rag-app", 6)
