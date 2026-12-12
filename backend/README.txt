Emotion model setup
===================

The training notebook defines EfficientNet-B0 with 5 outputs, 100x100 input,
RGB conversion, and ImageNet normalization:
  mean = [0.485, 0.456, 0.406]
  std  = [0.229, 0.224, 0.225]
  labels = [Angry, Fear, Happy, Sad, Suprise]

The backend accepts either a state_dict file or a checkpoint dictionary with a
"state_dict" (or "model_state_dict") entry. Checkpoint metadata may include
model_name/architecture, img_size, labels, normalize_mean, and normalize_std;
when present, these values are checked against the notebook configuration.

Local checkpoint
----------------
Place the trained best_b0.pt at backend/models/best_b0.pt, or set
EMOTION_MODEL_PATH to its absolute path before starting Uvicorn.

Hugging Face Hub
----------------
Set EMOTION_MODEL_REPO to a model repository ID. Optionally set
EMOTION_MODEL_FILENAME if the artifact is not named best_b0.pt. The checkpoint
is downloaded and cached by huggingface_hub when backend.model_infer imports.
For a private repository, set HF_TOKEN in the environment as supported by
huggingface_hub.

Example PowerShell setup:
  $env:EMOTION_MODEL_REPO = "your-account/your-emotion-model"
  $env:EMOTION_MODEL_FILENAME = "best_b0.pt"
  uvicorn backend.main:app --port 8000

Full serialized nn.Module files use Python pickle and are rejected by default.
Only set EMOTION_ALLOW_PICKLE_MODEL=1 for a trusted local checkpoint.

The current working copy has the emotion checkpoint at
backend/models/best_b0.pt. It is excluded from Git by the *.pt ignore rule, so
a fresh clone must receive the file separately or configure a Hugging Face
model repository. The checkpoint is a dictionary containing a state_dict and
metadata, not a serialized full nn.Module. The visible training notebook cells
configure and evaluate a model, but do not include a training loop or save
operation. The face detector's Caffe files are separate and cannot be used as
the emotion classifier.
