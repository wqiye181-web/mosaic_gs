#!/bin/bash

data_dir=$1
ns_method=$2
exp_file=$3

if [[ ! -d "$data_dir" ]]; then
  echo "Directory $data_dir does not exist."
  exit 1
fi

data_name=$(basename "$data_dir")
all_scenes=($(ls -d "$data_dir"/*/))

LOG_FILE="runtime_log.txt"
# all_scenes=("$data_dir"/Balloon2)  # Example scene names for testing
for scene in "${all_scenes[@]}"; do
  start_time=$(date +%s.%N)
  if [[ -f "$exp_file" ]]; then
    source "$exp_file"
    exp_name=$(basename "$exp_file" .txt)
    if [[ "$ns_method" == "mosaic_gs_nv" ]]; then
      parser_config="dynamic-gs-parser-config"
    else
      parser_config="dynamic-gs-parser-basic-config"
    fi
    ns-train "$ns_method" --data "$scene" --experiment-name "$exp_name" $METHOD_ARGS $parser_config $PARSER_ARGS
  else
    ns-train "$ns_method" --data "$scene"
  fi
  end_time=$(date +%s.%N)
  elapsed_time=$(echo "$end_time - $start_time" | bc)
  echo "Scene: $scene, Time taken: $elapsed_time seconds" >> $LOG_FILE
  echo "Finished training on $scene"
done

echo "Finished training all scenes in $data_dir"
