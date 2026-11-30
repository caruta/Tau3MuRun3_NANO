#!/bin/sh
# Usage:
#    source submitAllJobs.sh [Year] [isMC] [channel] [tag]
#    channel: signal (Tau3Mu) or control (DsPhiPi); tag defaults to Transformer_v1

helpstring="Usage: source submitAllJobs.sh [Year] [isMC: true|false] [channel: signal|control] [tag, default Transformer_v1]"

year=$1
MCflag=$2
channel=$3
tag=${4:-Transformer_v1}

if [ -z ${3+x} ] || { [ "$channel" != "signal" ] && [ "$channel" != "control" ]; }; then
    echo -e ${helpstring}
    return
fi

MCflag=$(echo "$MCflag" | tr '[:upper:]' '[:lower:]')

if [ "$MCflag" != "true" ] && [ "$MCflag" != "false" ]; then
    echo "$helpstring"
    return
fi

# Data eras and MC samples of each year come from Runs.json. The whole of Run 3 is processed with the
# same release as 2024 (the transformer ntuplizer only exists there); older MiniAOD is readable in it.
if [[ "$(pwd)" != *"CMSSW_15_"* ]] && [[ "$(pwd)" != *"CMSSW_16_"* ]] && [[ "$(pwd)" != *"CMSSW_17_"* ]]; then
    echo "WARNING: not inside a CMSSW_15/16/17 area: the transformer ntuplizer needs the release used for 2024"
fi
if [ "$(jq -r --arg y "$year" 'has($y)' Runs.json)" != "true" ]; then
    echo "year $year is not in Runs.json"; return
fi
if [ "$MCflag" == "false" ]; then
    type=""
    readarray -t era < <(jq -r --arg y "$year" '.[$y].Eras[]' Runs.json)
    for i in "${era[@]}"; do
        if [ ! -s "datasets/datasets_${year}_${i}.txt" ]; then
            echo "missing datasets/datasets_${year}_${i}.txt: run  python3 getDatset.py --year ${year}  first"; return
        fi
    done
else
    type="MC"
    readarray -t era < <(jq -r --arg y "$year" '.[$y].MC_era[]' Runs.json)
    if [ ${#era[@]} -eq 0 ]; then
        echo "no MC for $year in Runs.json: only the 2024 MC samples are used for the whole of Run 3"; return
    fi
fi
if [ ${#era[@]} -eq 0 ]; then
    echo "no eras for $year in Runs.json"; return
fi

for i in "${era[@]}"; do
    echo -e "\nData $i"
    python3 submit_CRAB.py --year ${year} --${type}era ${i} --channel ${channel} --tag ${tag}
    sleep 1
done
