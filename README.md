# PDC Assignment 02 - Food-101 Classifier (CSC334, Fall 2026)

## Student Information

- Student: ABDUL RAFAY MUHAMMAD
- Roll number: FA23-BCS-004
- Course: CSC334 Parallel and Distributed Computing (instructor: Qasim Malik)
- Project: Multi-GPU Food-101 classification with an automated retrain and deploy pipeline
- Framework / model: PyTorch, ResNet-50 (fine-tuned)

## Technologies

Kaggle (T4 x2), Food-101 dataset, PyTorch, Flask + gunicorn, Docker, Docker Hub, AWS EC2, Jenkins, GitHub.

## Project Structure

```text
config/FA23-BCS-004.json   per-student seed and split fractions
split.py                   instructor split script (unchanged)
train.txt, test.txt        my 70% train and 20% test image lists
data/                      incoming batch CSVs (image_id,label)
kaggle/                    train.py, kernel-metadata.json (Kaggle kernel)
app/                       Flask API (app.py, requirements.txt)
model/                     model.pt, metrics.json, classes.json used by the image
docs/jenkins_pipeline.sh   copy of the Jenkins Execute shell script
Dockerfile
README.md
```

## Part I - Training and serving

- ResNet-50 is fine-tuned on Kaggle with 2 GPUs (T4 x2) using the personal split.
- A Flask app serves the model with gunicorn on port 8000 inside a Docker image.
- Docker Hub image: `abdulrafaybhatti/fa23-bcs-004-food101` (tags `latest` and `build-N`).
- The image runs on an AWS EC2 VM as container `food101` (restart policy: always).

### API endpoints

- `GET /accuracy` returns JSON with accuracy, gpus, train_minutes, model_version, trained_on_batch, student_id.
- `POST /predict` takes a multipart form field named `image` and returns the label and confidence.

```text
curl http://<EC2-IP>:8000/accuracy
curl -F "image=@test.jpg" http://<EC2-IP>:8000/predict
```

## Part II - Automated retrain and deploy (Jenkins)

A GitHub push webhook starts the Jenkins job `fa23-bcs-004-pipeline`:

1. Detect a new CSV under `data/` with `git diff --name-only HEAD~1 HEAD -- data/`. If none, stop.
2. Version the Kaggle batches dataset and push the Kaggle kernel (T4 x2), then poll it (max 40 minutes).
3. Download the kernel output (model.pt, metrics.json, classes.json).
4. Compare the new accuracy with the running app's `/accuracy` (0 if the app is down).
5. If better: docker build, push `latest` and `build-N` to Docker Hub, replace the container, update the Kaggle checkpoint dataset and print "model deployed".
6. If not better: print "model rejected" and change nothing (the build still finishes SUCCESS).

Kaggle and Docker Hub credentials are stored in Jenkins Credentials and are never printed.
The full script is in `docs/jenkins_pipeline.sh`.