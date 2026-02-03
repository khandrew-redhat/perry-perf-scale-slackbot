#!/bin/bash

# Get the directory where the script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
VENV_DIR="$SCRIPT_DIR/venv"

# Cleanup function
cleanup() {
    echo ""
    echo "Stopping all services..."
    kill $MCP_PID $BACKEND_PID $FRONTEND_PID 2>/dev/null
    lsof -ti:5000 | xargs kill -9 2>/dev/null || true
    lsof -ti:8000 | xargs kill -9 2>/dev/null || true
    lsof -ti:5173 | xargs kill -9 2>/dev/null || true
    pkill -f "uvicorn.*mcp_server" 2>/dev/null || true
    pkill -f "uvicorn.*main:app" 2>/dev/null || true
    
    # Deactivate virtual environment if it was activated
    if [ -n "$VIRTUAL_ENV" ]; then
        echo "Deactivating virtual environment..."
        deactivate 2>/dev/null || true
    fi
    
    echo "All services stopped."
    exit 0
}

# Set up trap for cleanup on exit
trap cleanup EXIT INT TERM

# Clean up any existing processes
echo "Cleaning up any existing processes..."
lsof -ti:5000 | xargs kill -9 2>/dev/null && echo "  Stopped process on port 5000" || true
lsof -ti:8000 | xargs kill -9 2>/dev/null && echo "  Stopped process on port 8000" || true
lsof -ti:5173 | xargs kill -9 2>/dev/null && echo "  Stopped process on port 5173" || true
pkill -f "uvicorn.*mcp_server" 2>/dev/null && echo "  Stopped MCP Server processes" || true
pkill -f "uvicorn.*main:app" 2>/dev/null && echo "  Stopped Backend processes" || true
sleep 1

# Create virtual environment if it doesn't exist
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
fi

# Activate virtual environment
echo "Activating virtual environment..."
source "$VENV_DIR/bin/activate"

# Upgrade pip
echo "Upgrading pip..."
pip install --quiet --upgrade pip

# Install Python dependencies
echo "Installing Python dependencies..."
if [ -f "$SCRIPT_DIR/backend/requirements.txt" ]; then
    echo "  Installing backend requirements..."
    pip install --quiet -r "$SCRIPT_DIR/backend/requirements.txt"
fi

if [ -f "$SCRIPT_DIR/mcp-server/requirements.txt" ]; then
    echo "  Installing MCP server requirements..."
    pip install --quiet -r "$SCRIPT_DIR/mcp-server/requirements.txt"
fi

# Set models.corp environment variables if not already set
echo "Setting up models.corp environment variables..."

# Load environment variables from .env file if it exists
if [ -f "$SCRIPT_DIR/.env" ]; then
    echo "  Loading environment variables from .env file..."
    set -a
    source "$SCRIPT_DIR/.env"
    set +a
fi

# Set default API URLs and Model IDs (non-sensitive)
if [ -z "$GRANITE_MODEL_API" ]; then
    export GRANITE_MODEL_API="https://granite-3-3-8b-instruct--apicast-production.apps.int.stc.ai.prod.us-east-1.aws.paas.redhat.com:443"
fi
if [ -z "$GRANITE_MODEL_ID" ]; then
    export GRANITE_MODEL_ID="ibm-granite/granite-3.3-8b-instruct"
fi

if [ -z "$GEMINI_MODEL_API" ]; then
    export GEMINI_MODEL_API="https://gemini--apicast-production.apps.int.stc.ai.prod.us-east-1.aws.paas.redhat.com:443"
fi
if [ -z "$GEMINI_MODEL_ID" ]; then
    export GEMINI_MODEL_ID="gemini-2.0-flash"
fi

if [ -z "$CLAUDE_MODEL_API" ]; then
    export CLAUDE_MODEL_API="https://claude--apicast-production.apps.int.stc.ai.prod.us-east-1.aws.paas.redhat.com:443"
fi
if [ -z "$CLAUDE_MODEL_ID" ]; then
    export CLAUDE_MODEL_ID="claude-sonnet-4@20250514"
fi

# Check for required user keys (sensitive - must be set by user)
MISSING_KEYS=()
if [ -z "$GRANITE_USER_KEY" ]; then
    MISSING_KEYS+=("GRANITE_USER_KEY")
fi
if [ -z "$GEMINI_USER_KEY" ]; then
    MISSING_KEYS+=("GEMINI_USER_KEY")
fi
if [ -z "$CLAUDE_USER_KEY" ]; then
    MISSING_KEYS+=("CLAUDE_USER_KEY")
fi

if [ ${#MISSING_KEYS[@]} -gt 0 ]; then
    echo "  Warning: The following required environment variables are not set:"
    for key in "${MISSING_KEYS[@]}"; do
        echo "    - $key"
    done
    echo "  Please set these in your environment or create a .env file (see ENV_SETUP.md)"
    echo "  The application may not work correctly without these keys."
else
    echo "  Models.corp configuration loaded successfully"
fi

# Install frontend dependencies if node_modules doesn't exist
if [ ! -d "$SCRIPT_DIR/frontend/chatbot/node_modules" ]; then
    echo "Installing frontend dependencies..."
    (cd "$SCRIPT_DIR/frontend/chatbot" && npm install --silent)
fi

# Start MCP Server first (needed for vector store indexing)
echo ""
echo "Starting MCP Server (required for vector store)..."
(cd "$SCRIPT_DIR/mcp-server" && "$VENV_DIR/bin/uvicorn" mcp_server:app --reload --port 5000) &
MCP_PID=$!

# Wait for MCP server to be ready
echo "Waiting for MCP Server to be ready..."
sleep 3
for i in {1..10}; do
    if curl -s http://localhost:5000/extract > /dev/null 2>&1; then
        echo "MCP Server is ready!"
        break
    fi
    if [ $i -eq 10 ]; then
        echo "Warning: MCP Server may not be ready, but continuing..."
    else
        sleep 1
    fi
done

# Check if vector store exists and has content
echo "Checking vector store..."
VECTORSTORE_DIR="$SCRIPT_DIR/backend/chroma_db"
NEEDS_INDEXING=false

if [ ! -d "$VECTORSTORE_DIR" ] || [ ! -f "$VECTORSTORE_DIR/chroma.sqlite3" ]; then
    echo "  Vector store not found, will create it..."
    NEEDS_INDEXING=true
else
    # Check if vector store is empty by trying to count documents
    DOC_COUNT=$(cd "$SCRIPT_DIR/backend" && "$VENV_DIR/bin/python" -c "
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
try:
    embeddings = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2', model_kwargs={'device': 'cpu'})
    db = Chroma(persist_directory='chroma_db', embedding_function=embeddings)
    count = db._collection.count()
    print(count)
except Exception as e:
    print('0')
" 2>/dev/null || echo "0")
    
    if [ "$DOC_COUNT" = "0" ] || [ -z "$DOC_COUNT" ]; then
        echo "  Vector store is empty, will populate it..."
        NEEDS_INDEXING=true
    else
        echo "  Vector store exists with $DOC_COUNT documents"
    fi
fi

# Create/populate vector store if needed
if [ "$NEEDS_INDEXING" = true ]; then
    echo "Creating vector store (this may take a few minutes)..."
    (cd "$SCRIPT_DIR/backend" && PYTHONPATH="$SCRIPT_DIR/backend" "$VENV_DIR/bin/python" -m rag.index)
    if [ $? -eq 0 ]; then
        echo "  Vector store created successfully!"
    else
        echo "  Warning: Vector store creation may have failed, but continuing..."
    fi
fi

# Start remaining services
echo ""
echo "Starting remaining services..."

# Start Backend
(cd "$SCRIPT_DIR/backend" && "$VENV_DIR/bin/uvicorn" main:app --reload --port 8000) &
BACKEND_PID=$!

# Start Frontend
(cd "$SCRIPT_DIR/frontend/chatbot" && npm run dev) &
FRONTEND_PID=$!

echo "All services started!"
echo "MCP Server PID: $MCP_PID"
echo "Backend PID: $BACKEND_PID"
echo "Frontend PID: $FRONTEND_PID"
echo ""
echo "Press Ctrl+C to stop all services"

# Wait for interrupt
wait