#!/usr/bin/env bash
# Download the upstream prompts this project runs verbatim, pinned to fixed commits.
#   Dynamic Cheatsheet (MIT)  https://github.com/suzgunmirac/dynamic-cheatsheet
#   ACE (Apache-2.0)          https://github.com/ace-agent/ace
set -euo pipefail
cd "$(dirname "$0")/.."

DC_SHA=5cfe3c37e8e52b1d858d0f3df46e7f17c50991b9
ACE_SHA=82709de050e1db6e6ef2f07bcb0393560b94992a

get() {  # repo sha path dest
  mkdir -p "$(dirname "$4")"
  curl -fsSL "https://raw.githubusercontent.com/$1/$2/$3" -o "$4"
  echo "fetched $1@${2:0:7}:$3"
}

get suzgunmirac/dynamic-cheatsheet "$DC_SHA" prompts/curator_prompt_for_dc_cumulative.txt \
    third_party/dynamic-cheatsheet/prompts/curator_prompt_for_dc_cumulative.txt
get suzgunmirac/dynamic-cheatsheet "$DC_SHA" LICENSE third_party/dynamic-cheatsheet/LICENSE
get ace-agent/ace "$ACE_SHA" ace/prompts/reflector.py third_party/ace/ace/prompts/reflector.py
get ace-agent/ace "$ACE_SHA" ace/prompts/curator.py third_party/ace/ace/prompts/curator.py
get ace-agent/ace "$ACE_SHA" LICENSE.txt third_party/ace/LICENSE.txt

printf "dynamic-cheatsheet %s\nace %s\n" "$DC_SHA" "$ACE_SHA" > third_party/UPSTREAM_VERSIONS.txt
