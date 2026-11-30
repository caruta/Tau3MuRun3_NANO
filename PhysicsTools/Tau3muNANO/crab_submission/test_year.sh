#!/bin/bash
# Quick local test of the ntuplizer on one file per era (data) or per MC sample, before submitting a year.
# Usage (inside the CMSSW area, after cmsenv and voms-proxy-init -voms cms -rfc):
#    bash test_year.sh <year> [data|mc] [nevents, default 300]
# Runs both channels on the first file of each era/sample with that year's global tag and prints, per
# job, the exit code and the number of events and candidates written. Outputs go to test_<year>/.
year=$1; kind=${2:-data}; nev=${3:-300}
das=/cvmfs/cms.cern.ch/common/dasgoclient
cfgdir=$CMSSW_BASE/src/PhysicsTools/Tau3muNANO/test
mkdir -p test_$year
summary() {   # file, label
    python3 - "$1" "$2" <<'PY'
import sys, uproot
f, lab = sys.argv[1], sys.argv[2]
try:
    t = uproot.open(f)["Events"]
    n = {k: int(t[k].array(library="np").sum()) for k in t.keys() if k in ("nTau3Mu", "nCand2MuTrk")}
    print(f"   {lab}: {t.num_entries} events written, candidates {n}")
except Exception as e:
    print(f"   {lab}: cannot read output ({type(e).__name__}: {e})")
PY
}
if [ "$kind" == "data" ]; then
    readarray -t eras < <(jq -r --arg y "$year" '.[$y].Eras[]' Runs.json)
    for k in "${!eras[@]}"; do
        era=${eras[$k]}
        gt=$(jq -r --arg y "$year" --argjson k $k '.[$y].GTs[$k]' Runs.json)
        ds=$(head -1 datasets/datasets_${year}_${era}.txt 2>/dev/null)
        [ -z "$ds" ] && { echo "era $era: no datasets/datasets_${year}_${era}.txt (run getDatset.py)"; continue; }
        file=$($das -query="file dataset=$ds" -limit=1 | head -1)
        echo "== $year era $era  GT $gt  $file"
        for ch in Tau3Mu DsPhiPi; do
            out=test_$year/${ch}_${era}.root
            cmsRun $cfgdir/test_${ch}_cfg.py isMC=False globalTag=$gt maxEvents=$nev inputFiles=root://xrootd-cms.infn.it/$file > test_$year/${ch}_${era}.log 2>&1
            echo "   $ch exit code $? (log test_$year/${ch}_${era}.log)"
            ls *_output_Data*.root >/dev/null 2>&1 && mv -f $(ls -t *_output_Data*.root | head -1) $out
            summary $out $ch
        done
    done
else
    readarray -t mcs < <(jq -r --arg y "$year" '.[$y].MC_era[]' Runs.json)
    for k in "${!mcs[@]}"; do
        mc=${mcs[$k]}
        gt=$(jq -r --arg y "$year" --argjson k $k '.[$y].MC_GTs[$k]' Runs.json)
        ch=$(jq -r --arg y "$year" --argjson k $k '.[$y].MC_channel[$k]' Runs.json)
        pat=$(jq -r --arg y "$year" --argjson k $k '.[$y].MC_datasets[$k]' Runs.json)
        ds=$($das -query="dataset dataset=$pat" | head -1)
        [ -z "$ds" ] && { echo "$mc: no dataset matches $pat"; continue; }
        file=$($das -query="file dataset=$ds" -limit=1 | head -1)
        cfg=$([ "$ch" == "signal" ] && echo Tau3Mu || echo DsPhiPi)
        echo "== $year $mc ($cfg)  GT $gt  $ds"
        out=test_$year/${mc}.root
        cmsRun $cfgdir/test_${cfg}_cfg.py isMC=True globalTag=$gt maxEvents=$nev inputFiles=root://xrootd-cms.infn.it/$file \
            > test_$year/${mc}.log 2>&1
        echo "   exit code $? (log test_$year/${mc}.log)"
        ls *_output_MC*.root >/dev/null 2>&1 && mv -f $(ls -t *_output_MC*.root | head -1) $out
        summary $out $cfg
    done
fi
