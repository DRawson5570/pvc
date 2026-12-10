#!/usr/bin/env bash
cd ~/pvc-release-build-20261209
until grep -q RUNDONE r5/run.log 2>/dev/null; do sleep 30; done
# Docker build from the final patches
( cd r5/pvc && { date -Is; docker --version; nice -n 19 docker build --progress=plain --build-arg PVC_BUILD_JOBS=12 -t pvc-release-check:r5 .; echo "exit $?"; date -Is; docker image inspect --format "{{.Id}} {{.Size}}" pvc-release-check:r5; } > ../docker.log 2>&1 )
./stranger-b.sh
echo CHAINDONE > chain-b.done
