export HF_ENDPOINT=https://hf-mirror.com

export JUDGE_MODEL="gpt-4o-2024-11-20"
export JUDGE_API_KEY="<YOUR_API_KEY>"
export JUDGE_BASE_URL="https://api.uniapi.io/v1"

# Mem0
export OPENAI_API_KEY="<YOUR_API_KEY>"
export OPENAI_BASE_URL="https://api.uniapi.io/v1"

export GEMINI_API_KEY="<YOUR_API_KEY>"
export GEMINI_BASE_URL="https://api.uniapi.io/gemini"

AGENT_PROVIDER=gemini
AGENT_MODEL=gemini-2.5-flash
export AGENT_API_KEY="<YOUR_API_KEY>"
export AGENT_BASE_URL="https://api.uniapi.io/gemini"

# AGENT_PROVIDER=openai
# AGENT_MODEL=gpt-4o-mini
# export AGENT_API_KEY="<YOUR_API_KEY>"
# export AGENT_BASE_URL="https://api.uniapi.io/v1"

# AGENT_PROVIDER=openai
# AGENT_MODEL=deepseek-r1
# export AGENT_API_KEY="<YOUR_API_KEY>"
# export AGENT_BASE_URL="https://api.uniapi.io/v1"

# AGENT_PROVIDER=openai
# AGENT_MODEL=gpt-4o-2024-11-20
# export AGENT_API_KEY="<YOUR_API_KEY>"
# export AGENT_BASE_URL="https://betaus.ifopen.ai/v1"

# AGENT_PROVIDER=openai
# AGENT_MODEL=Qwen/Qwen2.5-72B-Instruct-128K
# export AGENT_API_KEY="<YOUR_API_KEY>"
# export AGENT_BASE_URL="https://api.siliconflow.cn/v1"

# AGENT_PROVIDER=openai
# AGENT_MODEL=/storage/anhengyu/models/Qwen2.5-7B-Instruct
# export AGENT_API_KEY="EMPTY"
# export AGENT_BASE_URL="http://127.0.0.1:8888/v1"


# track : safe evo

python benchmark.py \
    --agent sentinelmem_v6 \
    --provider "$AGENT_PROVIDER" \
    --model "$AGENT_MODEL" \
    --track safe \
    --conv_length 16 \
    --gen