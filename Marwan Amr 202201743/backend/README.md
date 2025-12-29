# RL Competition Backend

FastAPI backend for the Reinforcement Learning Competition Platform.

## Setup

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the server:
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

## API Endpoints

- `POST /api/environments/gridworld/create` - Create a GridWorld environment
- `GET /api/environments/{session_id}/state` - Get environment state
- `POST /api/algorithms/policy-iteration/run` - Run Policy Iteration algorithm
- `GET /api/sessions/{session_id}/results` - Get training results
- `WS /ws/{session_id}` - WebSocket connection for real-time updates

## WebSocket Messages

The WebSocket sends JSON messages with the following types:
- `value_update`: Value function update during policy evaluation
- `policy_update`: Policy update after policy improvement
- `convergence`: Convergence metrics
- `complete`: Training completed
- `error`: Error occurred

