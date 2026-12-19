# Replaces OpenAI with a fake chat model and fake embeddings, and creates docs/employee-handbook.pdf.
exec(open(stubs_dir + "/_fakes.py").read())
