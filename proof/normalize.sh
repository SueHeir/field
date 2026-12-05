#!/usr/bin/env bash
# Normalise a sweep transcript for an old-vs-new diff.
#
# Two sources of per-run noise, neither of them a number this branch touches:
#  * OpenMPI's TCP-interface complaint. bench_periodic_halo passes launcher
#    stderr through verbatim on purpose, and it carries a fresh job id each run
#    and interleaves with stdout at a different point each run.
#  * cargo's "Finished in 0.03s".
# Everything else is compared literally, including every residual.
sed -e 's/\[\[[0-9]\+,1\],[0-9]\+\]/[[JOB,1],R]/g' \
    -e 's#\(Finished `release` profile .*\) in [0-9.]*s#\1 in Xs#' \
    -e 's#\(elizabeth-hpc/x86_64/\)[0-9a-f]\{6,\}#\1COMMIT#g' "$1" \
  | sed -e 's#\[elizabeth-hpc\]\[\[JOB,1\],R\]\[[^]]*\]##g' \
        -e 's#Unable to find reachable pairing between local and remote interfaces##g' \
  | grep -v '^[[:space:]]*$'
