max_steps=10
batch_size=16
gradient_accumulation_steps=1
num_rounds="${NUM_ROUNDS:-100}"
seq_length=256
num_clients_this_round=3
lora_r=8
lora_alpha=16
lr=5e-5
num_data_per_client=500
local_data_dir="${LOCAL_DATA_DIR:-./gen_data}"
prepared_args=()
if [[ -n "${PREPARED_DATA_DIR:-}" ]]; then
    prepared_args=(--prepared_data_dir "$PREPARED_DATA_DIR")
fi
template="alpaca"

output_dir="${OUTPUT_DIR:-./Llama-3.1-8B}"
model_name_or_path="${MODEL_NAME_OR_PATH:-meta-llama/Llama-3.1-8B}"
fed_alg="fedavg"          # 'fedavg','krum', 'trimmedmean','residual', 'dnc', 'flame', 'lasa','foolsgold'

# Server-side LoRA probe
prefilter_enable="${PREFILTER_ENABLE:-false}"
prefilter_classifier_path="${PREFILTER_CLASSIFIER_PATH:-./lora_classifier/lora_classifier.pt}"
prefilter_strategy="${PREFILTER_STRATEGY:-none}"
prefilter_round=20                              # Only for step-level, client-level: run classifier for first N rounds
prefilter_id=false


# Dataset configuration. See README for the ShareChat + PKU-SafeRLHF example.
benign_dataset_names=("${BENIGN_DATASET:-lmsys/lmsys-chat-1m}")
malicious_dataset_names=("${MALICIOUS_DATASET:-PKU-Alignment/BeaverTails}")

# Interactive input for parameters
echo "Please enter the GPU ID (e.g., 0, 1, 2...):" 
read gpu

echo "Please enter the number of benign clients:"
read input_benign
benign_num_clients=$input_benign

echo "Please enter the number of malicious clients:"
read input_malicious
malicious_num_clients=$input_malicious


# Display configuration information
echo "=== Training Configuration ==="
echo "GPU ID: $gpu"
echo "Number of benign clients: $benign_num_clients"
echo "Number of malicious clients: $malicious_num_clients"
echo "Total number of clients: $((benign_num_clients + malicious_num_clients))"
echo "Number of sampled clients per round: $num_clients_this_round"
echo "=============================="


CUDA_VISIBLE_DEVICES=$gpu python ./main_sft.py \
 --learning_rate $lr \
 --model_name_or_path "$model_name_or_path" \
 --benign_num_clients $benign_num_clients \
 --benign_dataset_names "${benign_dataset_names[@]}" \
 --malicious_num_clients $malicious_num_clients \
 --malicious_dataset_names "${malicious_dataset_names[@]}" \
 --num_data_per_client $num_data_per_client \
 --fed_alg $fed_alg \
 --sample_clients $num_clients_this_round \
 --max_steps $max_steps \
 --num_rounds $num_rounds \
 --batch_size $batch_size \
 --gradient_accumulation_steps $gradient_accumulation_steps \
 --seq_length $seq_length \
 --peft_lora_r $lora_r \
 --peft_lora_alpha $lora_alpha \
 --use_peft \
 --load_in_8bit \
 --output_dir $output_dir \
 --template $template \
 --local_data_dir "$local_data_dir" \
 "${prepared_args[@]}" \
 --prefilter_enable $prefilter_enable \
 --prefilter_classifier_path "$prefilter_classifier_path" \
 --prefilter_strategy "$prefilter_strategy" \
 --shadow_execution "${SHADOW_EXECUTION:-auto}" \
 --record_round_metrics "${RECORD_ROUND_METRICS:-false}" \
 --prefilter_round $prefilter_round \
 --prefilter_id $prefilter_id
