# Gemini AI Integration Setup

This project has been updated to use Google's Gemini AI instead of OpenAI for game generation.

## Setup Instructions

1. **Get a Gemini API Key**
   - Visit [Google AI Studio](https://ai.google.dev/)
   - Sign in with your Google account
   - Click "Get API Key" to create a new API key
   - Copy your API key

2. **Set Environment Variable**
   ```bash
   export GEMINI_API_KEY='your-api-key-here'
   ```
   
   Or add it to your `.bashrc`, `.zshrc`, or `.env` file:
   ```bash
   echo 'export GEMINI_API_KEY="your-api-key-here"' >> ~/.zshrc
   source ~/.zshrc
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Application**
   ```bash
   python game.py
   ```

## Changes Made

- Replaced `openai` package with `google-generativeai`
- Updated API calls to use Gemini 2.0 Flash Thinking model
- Added thinking configuration for enhanced reasoning
- Changed environment variable from `OPENAI_API_KEY` to `GEMINI_API_KEY`
- Updated error messages and configuration
- Configured generation parameters for optimal game development
- Enhanced game generation with comprehensive requirements including:
  - Start, Pause, Restart, Stop controls
  - Fullscreen and Exit Fullscreen functionality
  - Keyboard shortcuts (F key for fullscreen toggle)
  - Game state management
  - Score tracking and high scores
  - Responsive design

## Thinking Configuration

The application uses Gemini's thinking capabilities to:
- Better understand game requirements
- Generate more coherent and functional code
- Provide better error handling and game logic
- Create more engaging and creative games

The thinking configuration includes optimized parameters for game development tasks.

## API Documentation

For more information about the Gemini API, visit:
- [Gemini API Documentation](https://ai.google.dev/gemini-api/docs/text-generation)
- [Google AI Python SDK](https://github.com/google/generative-ai-python)

## Model Used

The application now uses the `gemini-2.0-flash-thinking-exp` model, which is:
- Advanced thinking capabilities for better reasoning
- Fast and efficient for complex code generation
- Enhanced problem-solving abilities
- Configured with thinking budget for optimal performance

You can change the model in `game.py` by modifying this line:
```python
model = genai.GenerativeModel('gemini-2.0-flash-thinking-exp')
```

The current configuration includes:
- **Temperature**: 0.7 (balanced creativity and consistency)
- **Max Output Tokens**: 8192 (sufficient for complete game code)
- **Thinking Budget**: Optimized for game development tasks

Available models include:
- `gemini-2.0-flash-thinking-exp` (current choice - best for complex reasoning)
- `gemini-1.5-flash` (fast general purpose)
- `gemini-1.5-pro` (for more complex tasks)
- `gemini-1.0-pro` (legacy model)
