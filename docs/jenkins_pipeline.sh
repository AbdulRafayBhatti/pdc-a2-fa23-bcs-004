set +x
echo "--- detect new batch ---"
CHANGED=$(git diff --name-only HEAD~1 HEAD -- data/ || true)
echo "changed under data/: [$CHANGED]"
NEW_CSV=$(echo "$CHANGED" | grep -E '^data/.*\.csv$' || true)
if [ -z "$NEW_CSV" ]; then
  echo "No new batch detected. Stopping pipeline."
  exit 0
fi
echo "New batch found:"
echo "$NEW_CSV"

set -e
BATCH_FILE=$(echo "$NEW_CSV" | tail -n 1)
BATCH_NAME=$(basename "$BATCH_FILE")
DS="$KAGGLE_USERNAME/fa23-bcs-004-batches"
DSC="$KAGGLE_USERNAME/fa23-bcs-004-ckpt"
KERNEL="$KAGGLE_USERNAME/fa23-bcs-004-train"
IMAGE="$DOCKERHUB_USER/fa23-bcs-004-food101"
APP_URL="http://127.0.0.1:8000"

echo "--- version Kaggle dataset ---"
rm -rf "$WORKSPACE/kg_batches"
mkdir -p "$WORKSPACE/kg_batches"
kaggle datasets download -d "$DS" -p "$WORKSPACE/kg_batches" --unzip
cp "$BATCH_FILE" "$WORKSPACE/kg_batches/$BATCH_NAME"
printf '%s' "$BATCH_NAME" > "$WORKSPACE/kg_batches/current.txt"
printf '{"title":"fa23-bcs-004-batches","id":"%s","licenses":[{"name":"CC0-1.0"}]}' "$DS" > "$WORKSPACE/kg_batches/dataset-metadata.json"
ls -l "$WORKSPACE/kg_batches"
kaggle datasets version -p "$WORKSPACE/kg_batches" -m "jenkins build $BUILD_NUMBER: $BATCH_NAME"

echo "--- wait for dataset ---"
for i in $(seq 1 40); do
  S=$(kaggle datasets status "$DS" | tail -n 1)
  echo "dataset status [$i]: $S"
  if [ "$S" = "ready" ]; then break; fi
  sleep 15
done
if [ "$S" != "ready" ]; then echo "dataset not ready in time"; exit 1; fi
echo "dataset versioned OK"

echo "--- push Kaggle kernel (T4 x2) ---"
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4
sleep 20

echo "--- poll kernel status (max 40 min) ---"
ACTIVE=0
DONE=0
for i in $(seq 1 80); do
  S=$(kaggle kernels status "$KERNEL" 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z_]*' | tail -n 1 | sed 's/KernelWorkerStatus\.//' || true)
  echo "kernel status [$i/80]: $S"
  case "$S" in
    QUEUED|RUNNING|NEW_SCRIPT)
      ACTIVE=1
      ;;
    COMPLETE)
      if [ "$ACTIVE" = "1" ]; then DONE=1; break; fi
      ;;
    ERROR|CANCEL_ACKNOWLEDGED|CANCEL_REQUESTED)
      if [ "$ACTIVE" = "1" ] || [ "$i" -ge 6 ]; then
        echo "kernel failed with status $S"
        exit 1
      fi
      ;;
  esac
  sleep 30
done
if [ "$DONE" != "1" ]; then echo "kernel did not finish in 40 minutes"; exit 1; fi
echo "kernel finished OK"

echo "--- download kernel output ---"
OUT="$WORKSPACE/kout"
rm -rf "$OUT"
mkdir -p "$OUT"
kaggle kernels output "$KERNEL" -p "$OUT"
ls -l "$OUT"
for f in model.pt metrics.json classes.json; do
  if [ ! -s "$OUT/$f" ]; then echo "missing output file: $f"; exit 1; fi
done

jget() {
  python3 -c '
import json,sys
try:
    print(json.load(sys.stdin)[sys.argv[1]])
except Exception:
    print("")
' "$1"
}

python3 - "$OUT/metrics.json" "build-$BUILD_NUMBER" <<'PY'
import json, sys
p, ver = sys.argv[1], sys.argv[2]
m = json.load(open(p))
m["model_version"] = ver
json.dump(m, open(p, "w"), indent=2)
PY
cat "$OUT/metrics.json"

echo "--- compare accuracy ---"
NEW_ACC=$(jget accuracy < "$OUT/metrics.json")
OLD_ACC=$(curl -s -m 10 "$APP_URL/accuracy" | jget accuracy || true)
if [ -z "$OLD_ACC" ]; then OLD_ACC=0; fi
echo "old accuracy (running app): $OLD_ACC"
echo "new accuracy (retrained):   $NEW_ACC"
DECISION=$(python3 -c 'import sys; print("yes" if float(sys.argv[1]) > float(sys.argv[2]) else "no")' "$NEW_ACC" "$OLD_ACC")

if [ "$DECISION" != "yes" ]; then
  echo "model rejected"
  exit 0
fi

echo "--- accepted: build and push image ---"
OLD_IMG=$(docker inspect -f '{{.Image}}' food101 2>/dev/null || true)
mkdir -p "$WORKSPACE/model"
cp "$OUT/model.pt" "$OUT/metrics.json" "$OUT/classes.json" "$WORKSPACE/model/"
docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
printf '%s' "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
docker push "$IMAGE:latest"
docker push "$IMAGE:build-$BUILD_NUMBER"
docker logout

echo "--- replace running container ---"
docker rm -f food101 || true
docker run -d --name food101 --restart always -p 8000:8000 "$IMAGE:latest"
OK=0
for i in $(seq 1 24); do
  V=$(curl -s -m 5 "$APP_URL/accuracy" | jget model_version || true)
  echo "app model_version [$i]: $V"
  if [ "$V" = "build-$BUILD_NUMBER" ]; then OK=1; break; fi
  sleep 5
done
if [ "$OK" != "1" ]; then
  echo "new container failed health check, rolling back"
  docker rm -f food101 || true
  if [ -n "$OLD_IMG" ]; then docker run -d --name food101 --restart always -p 8000:8000 "$OLD_IMG"; fi
  exit 1
fi

echo "--- update Kaggle checkpoint dataset ---"
CK="$WORKSPACE/kg_ckpt"
rm -rf "$CK"
mkdir -p "$CK"
cp "$OUT/model.pt" "$OUT/metrics.json" "$OUT/classes.json" "$CK/"
printf '{"title":"fa23-bcs-004-ckpt","id":"%s","licenses":[{"name":"CC0-1.0"}]}' "$DSC" > "$CK/dataset-metadata.json"
kaggle datasets version -p "$CK" -m "jenkins build $BUILD_NUMBER: accuracy $NEW_ACC"
for i in $(seq 1 60); do
  S=$(kaggle datasets status "$DSC" | tail -n 1)
  echo "ckpt dataset status [$i]: $S"
  if [ "$S" = "ready" ]; then break; fi
  sleep 15
done
if [ "$S" != "ready" ]; then echo "ckpt dataset not ready in time"; exit 1; fi

docker image prune -f || true
echo "model deployed"