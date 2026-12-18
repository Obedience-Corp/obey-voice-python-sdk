set working-directory := '..'

# Tests that need no engine.
unit *args:
    uv run --locked pytest tests/unit {{args}}

# A real engine in a temporary home, silent, with a scripted model. ENGINE is an obey-voice binary.
live ENGINE *args:
    OBEY_VOICE_SDK_ENGINE="{{ENGINE}}" uv run --locked pytest tests/live {{args}}
