"""Fetch the complete, pinned model including its speech tokenizer."""
from huggingface_hub import snapshot_download
from synthesize import MODEL_ID, MODEL_PATH, MODEL_REVISION

if __name__ == "__main__":
    print(snapshot_download(MODEL_ID, revision=MODEL_REVISION,
                            local_dir=str(MODEL_PATH), max_workers=2))
