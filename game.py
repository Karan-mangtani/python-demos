from flask import Flask, render_template, request, jsonify, send_from_directory
from google import genai
from google.genai import types
import os
import uuid
import json
import re  # Add regex support for better extraction

app = Flask(__name__)

# You should set your Gemini API key as an environment variable
# os.environ['GEMINI_API_KEY'] = 'your-api-key'
gemini_api_key = os.environ.get('GEMINI_API_KEY')
if gemini_api_key:
    os.environ['GOOGLE_API_KEY'] = gemini_api_key

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate_game', methods=['POST'])
def generate_game():
    game_name = request.form.get('game_name')
    
    if not game_name:
        return jsonify({'error': 'Please provide a game name'}), 400
    
    try:
        # Call Gemini API with thinking configuration
        client = genai.Client()
        
        prompt = f"""You are an expert game development assistant. Create a complete, fully functional browser game called '{game_name}' in a single HTML file.

REQUIREMENTS:
1. Complete HTML structure with DOCTYPE, head, and body tags
2. Embedded CSS for attractive styling
3. Complete JavaScript game logic
4. Essential game controls: START, PAUSE, RESTART, STOP, FULLSCREEN, and EXIT FULLSCREEN buttons
5. Game state management (playing, paused, stopped, game over)
6. Score tracking and display
7. Clear game instructions
8. Responsive design that works on different screen sizes
9. Sound effects (optional but preferred)
10. Win/lose conditions with appropriate feedback
11. Fullscreen functionality for immersive gaming experience

GAME ANALYSIS:
Based on the game name '{game_name}', implement appropriate game mechanics:
- If it's an action game: include movement, collision detection, enemies/obstacles
- If it's a puzzle game: include logic challenges, level progression, hints
- If it's a strategy game: include resource management, decision making
- If it's an arcade game: include scoring, lives, increasing difficulty
- If it's a card/board game: include proper rules, turn management, AI opponent

TECHNICAL REQUIREMENTS:
- Use HTML5 Canvas or DOM elements for graphics
- Implement smooth animations using requestAnimationFrame
- Include keyboard and/or mouse controls
- Add game loop with proper timing
- Implement collision detection if needed
- Include local storage for high scores
- Add visual feedback for all interactions
- Ensure the game runs smoothly at 60fps
- Support fullscreen mode for immersive gameplay
- Include keyboard shortcuts (F key for fullscreen toggle)
- Fixed landscape layout with NO scrolling (horizontal, vertical, or bottom)
- Viewport should be locked and prevent zooming
- Game content must fit within visible screen boundaries
- Use flexbox layout with controls fixed at bottom

STYLING REQUIREMENTS:
- Modern, attractive UI design
- Clear button styles with hover effects
- Proper spacing and layout
- Game area clearly defined and centered
- Score and status displays prominently placed
- Responsive design for mobile and desktop
- Fixed landscape layout with no horizontal/vertical scrolling
- Essential controls positioned at the bottom of the screen
- Viewport locked to prevent unwanted scrolling
- Full-screen utilization with proper aspect ratios

The game should be immediately playable when the HTML file is opened in a browser. Make it engaging, polished, and complete with all standard game features."""
        
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=5024)
            ),
        )
        
        # Extract the generated game code from the response
        game_code = response.text
        
        # Extract just the HTML content (assuming the model returns properly formatted code)
        html_content = extract_html_from_response(game_code)
        
        # Ensure the HTML content has proper structure
        html_content = ensure_complete_html(html_content, game_name)
        
        # Generate a unique ID for this game
        game_id = str(uuid.uuid4())
        
        # Save the generated game to a file (optional)
        # Create static/games directory if it doesn't exist
        os.makedirs('static/games', exist_ok=True)
        
        # Save the generated game to a file with metadata
        game_path = f'static/games/{game_id}.html'
        with open(game_path, 'w') as f:
            f.write(html_content)
            
        # Save game metadata
        save_game_metadata(game_id, game_name, game_path)
        
        return jsonify({'success': True, 'game_code': html_content, 'game_id': game_id})
    
    except Exception as e:
        print(f"Error generating game: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/list_games', methods=['GET'])
def list_games():
    """Return a list of all generated games"""
    try:
        games = get_all_games()
        return jsonify({'success': True, 'games': games})
    except Exception as e:
        print(f"Error listing games: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/game/<game_id>', methods=['GET'])
def get_game(game_id):
    """Return a specific game by ID"""
    try:
        games = get_all_games()
        for game in games:
            if game['id'] == game_id:
                # Return the game HTML content
                with open(game['path'], 'r') as f:
                    game_content = f.read()
                return jsonify({'success': True, 'game_code': game_content, 'game_name': game['name']})
        
        return jsonify({'error': 'Game not found'}), 404
    except Exception as e:
        print(f"Error getting game: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/delete_game/<game_id>', methods=['DELETE'])
def delete_game(game_id):
    """Delete a specific game by ID"""
    try:
        games = get_all_games()
        game_to_delete = None
        
        # Find the game to delete
        for game in games:
            if game['id'] == game_id:
                game_to_delete = game
                break
        
        if not game_to_delete:
            return jsonify({'error': 'Game not found'}), 404
        
        # Delete the game file
        if os.path.exists(game_to_delete['path']):
            os.remove(game_to_delete['path'])
        
        # Remove from metadata
        games = [game for game in games if game['id'] != game_id]
        
        # Update metadata file
        metadata_file = os.path.join('static/games', 'games_metadata.json')
        with open(metadata_file, 'w') as f:
            json.dump(games, f, indent=2)
        
        return jsonify({'success': True, 'message': 'Game deleted successfully'})
    
    except Exception as e:
        print(f"Error deleting game: {str(e)}")
        return jsonify({'error': str(e)}), 500

def extract_html_from_response(response):
    """
    Extract HTML content from the API response, which might contain markdown code blocks
    """
    # Check if the response contains a markdown code block
    if "```html" in response:
        # Extract content between ```html and ``` tags
        start = response.find("```html") + 7
        end = response.find("```", start)
        html_content = response[start:end].strip()
    elif "```" in response:
        # Extract content between ``` and ``` tags (any language)
        matches = re.findall(r"```(?:\w+)?\n(.*?)\n```", response, re.DOTALL)
        if matches:
            # Use the first code block found
            html_content = matches[0].strip()
        else:
            # Fallback to old method
            start = response.find("```") + 3
            end = response.find("```", start)
            html_content = response[start:end].strip()
    else:
        # If no code blocks, assume the entire response is HTML
        html_content = response
    
    return html_content

def ensure_complete_html(html_content, game_name):
    """
    Ensure that the HTML content has proper structure with DOCTYPE, head and body tags,
    and includes basic game controls if missing
    """
    # Check if the content already has a DOCTYPE
    if "<!DOCTYPE" not in html_content and "<html" not in html_content:
        # Wrap the content in proper HTML structure
        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no, viewport-fit=cover">
    <meta name="mobile-web-app-capable" content="yes">
    <meta name="apple-mobile-web-app-capable" content="yes">
    <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
    <title>{game_name}</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        html, body {{
            height: 100%;
            overflow: hidden;
            font-family: Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }}
        
        body {{
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }}
        
        .game-header {{
            text-align: center;
            padding: 10px 0;
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
        }}
        
        .game-header h1 {{
            color: white;
            font-size: 2rem;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }}
        
        #gameArea {{
            flex: 1;
            display: flex;
            align-items: center;
            justify-content: center;
            margin: 10px;
            background: rgba(255, 255, 255, 0.95);
            border-radius: 15px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.1);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.2);
            overflow: hidden;
            position: relative;
        }}
        
        .game-controls {{
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 15px;
            padding: 15px;
            background: rgba(0, 0, 0, 0.8);
            backdrop-filter: blur(10px);
            flex-wrap: wrap;
        }}
        
        .game-controls button {{
            padding: 12px 24px;
            font-size: 14px;
            font-weight: bold;
            border: none;
            border-radius: 25px;
            cursor: pointer;
            background: linear-gradient(45deg, #4CAF50, #45a049);
            color: white;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(76, 175, 80, 0.3);
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        
        .game-controls button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(76, 175, 80, 0.4);
        }}
        
        .game-controls button:active {{
            transform: translateY(0);
        }}
        
        .game-controls button:disabled {{
            background: linear-gradient(45deg, #cccccc, #999999);
            cursor: not-allowed;
            transform: none;
            box-shadow: none;
        }}
        
        .fullscreen-btn {{
            background: linear-gradient(45deg, #2196F3, #1976D2) !important;
            box-shadow: 0 4px 15px rgba(33, 150, 243, 0.3) !important;
        }}
        
        .fullscreen-btn:hover {{
            box-shadow: 0 6px 20px rgba(33, 150, 243, 0.4) !important;
        }}
        
        .exit-fullscreen-btn {{
            background: linear-gradient(45deg, #FF5722, #D84315) !important;
            box-shadow: 0 4px 15px rgba(255, 87, 34, 0.3) !important;
        }}
        
        .exit-fullscreen-btn:hover {{
            box-shadow: 0 6px 20px rgba(255, 87, 34, 0.4) !important;
        }}
        
        .score-display {{
            position: absolute;
            top: 15px;
            right: 15px;
            background: rgba(0, 0, 0, 0.7);
            color: white;
            padding: 10px 15px;
            border-radius: 20px;
            font-weight: bold;
            font-size: 16px;
        }}
        
        .game-status {{
            position: absolute;
            top: 15px;
            left: 15px;
            background: rgba(0, 0, 0, 0.7);
            color: white;
            padding: 10px 15px;
            border-radius: 20px;
            font-weight: bold;
        }}
        
        /* Responsive adjustments */
        @media (max-width: 768px) {{
            .game-controls {{
                padding: 10px;
                gap: 10px;
            }}
            
            .game-controls button {{
                padding: 10px 16px;
                font-size: 12px;
            }}
            
            .game-header h1 {{
                font-size: 1.5rem;
            }}
        }}
        
        /* Prevent text selection and scrolling */
        * {{
            -webkit-user-select: none;
            -moz-user-select: none;
            -ms-user-select: none;
            user-select: none;
            -webkit-touch-callout: none;
            -webkit-tap-highlight-color: transparent;
        }}
    </style>
</head>
<body>
<div class="game-header">
    <h1>{game_name}</h1>
</div>
<div id="gameArea">
    <div class="game-status" id="gameStatus">Ready to Play</div>
    <div class="score-display">Score: <span id="scoreValue">0</span></div>
{html_content}
</div>
<div class="game-controls">
    <button id="startBtn" onclick="startGame()">Start</button>
    <button id="pauseBtn" onclick="pauseGame()" disabled>Pause</button>
    <button id="restartBtn" onclick="restartGame()">Restart</button>
    <button id="stopBtn" onclick="stopGame()" disabled>Stop</button>
    <button id="fullscreenBtn" onclick="enterFullscreen()" class="fullscreen-btn">Fullscreen</button>
    <button id="exitFullscreenBtn" onclick="exitFullscreen()" class="exit-fullscreen-btn" style="display: none;">Exit Fullscreen</button>
</div>
<script>
    // Basic game state management if not already implemented
    if (typeof gameState === 'undefined') {{
        let gameState = 'stopped'; // 'stopped', 'playing', 'paused'
        let gameScore = 0;
        
        function updateGameStatus(status) {{
            const statusElement = document.getElementById('gameStatus');
            if (statusElement) statusElement.textContent = status;
        }}
        
        function updateScore(score) {{
            gameScore = score || gameScore;
            const scoreElement = document.getElementById('scoreValue');
            if (scoreElement) scoreElement.textContent = gameScore;
        }}
        
        function startGame() {{
            gameState = 'playing';
            document.getElementById('startBtn').disabled = true;
            document.getElementById('pauseBtn').disabled = false;
            document.getElementById('stopBtn').disabled = false;
            updateGameStatus('Playing');
            // Call custom start function if it exists
            if (typeof customStartGame === 'function') customStartGame();
        }}
        
        function pauseGame() {{
            if (gameState === 'playing') {{
                gameState = 'paused';
                document.getElementById('pauseBtn').textContent = 'Resume';
                updateGameStatus('Paused');
                // Call custom pause function if it exists
                if (typeof customPauseGame === 'function') customPauseGame();
            }} else if (gameState === 'paused') {{
                gameState = 'playing';
                document.getElementById('pauseBtn').textContent = 'Pause';
                updateGameStatus('Playing');
                // Call custom resume function if it exists
                if (typeof customResumeGame === 'function') customResumeGame();
            }}
        }}
        
        function restartGame() {{
            gameState = 'playing';
            gameScore = 0;
            updateScore(0);
            document.getElementById('startBtn').disabled = true;
            document.getElementById('pauseBtn').disabled = false;
            document.getElementById('pauseBtn').textContent = 'Pause';
            document.getElementById('stopBtn').disabled = false;
            updateGameStatus('Restarted');
            // Call custom restart function if it exists
            if (typeof customRestartGame === 'function') customRestartGame();
        }}
        
        function stopGame() {{
            gameState = 'stopped';
            document.getElementById('startBtn').disabled = false;
            document.getElementById('pauseBtn').disabled = true;
            document.getElementById('pauseBtn').textContent = 'Pause';
            document.getElementById('stopBtn').disabled = true;
            updateGameStatus('Stopped');
            // Call custom stop function if it exists
            if (typeof customStopGame === 'function') customStopGame();
        }}
        
        function enterFullscreen() {{
            const gameArea = document.getElementById('gameArea');
            if (gameArea.requestFullscreen) {{
                gameArea.requestFullscreen();
            }} else if (gameArea.webkitRequestFullscreen) {{ /* Safari */
                gameArea.webkitRequestFullscreen();
            }} else if (gameArea.msRequestFullscreen) {{ /* IE11 */
                gameArea.msRequestFullscreen();
            }}
        }}
        
        function exitFullscreen() {{
            if (document.exitFullscreen) {{
                document.exitFullscreen();
            }} else if (document.webkitExitFullscreen) {{ /* Safari */
                document.webkitExitFullscreen();
            }} else if (document.msExitFullscreen) {{ /* IE11 */
                document.msExitFullscreen();
            }}
        }}
        
        // Listen for fullscreen changes
        document.addEventListener('fullscreenchange', handleFullscreenChange);
        document.addEventListener('webkitfullscreenchange', handleFullscreenChange);
        document.addEventListener('msfullscreenchange', handleFullscreenChange);
        
        function handleFullscreenChange() {{
            const fullscreenBtn = document.getElementById('fullscreenBtn');
            const exitFullscreenBtn = document.getElementById('exitFullscreenBtn');
            
            if (document.fullscreenElement || document.webkitFullscreenElement || document.msFullscreenElement) {{
                // Entered fullscreen
                fullscreenBtn.style.display = 'none';
                exitFullscreenBtn.style.display = 'inline-block';
            }} else {{
                // Exited fullscreen
                fullscreenBtn.style.display = 'inline-block';
                exitFullscreenBtn.style.display = 'none';
            }}
        }}
        
        // Add keyboard shortcut for fullscreen (F11 alternative: F key)
        document.addEventListener('keydown', function(event) {{
            if (event.key === 'f' || event.key === 'F') {{
                if (!document.fullscreenElement && !document.webkitFullscreenElement && !document.msFullscreenElement) {{
                    enterFullscreen();
                }} else {{
                    exitFullscreen();
                }}
                event.preventDefault();
            }}
        }});
    }}
</script>
</body>
</html>"""
    else:
        # Check if basic controls are missing and add them
        if not any(control in html_content.lower() for control in ['start', 'pause', 'restart', 'stop']):
            # Find the body tag and add controls after it
            body_start = html_content.find('<body>')
            if body_start != -1:
                body_end = html_content.find('>', body_start) + 1
                controls_html = f"""
<style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    html, body {{ height: 100%; overflow: hidden; font-family: Arial, sans-serif; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }}
    body {{ display: flex; flex-direction: column; justify-content: space-between; }}
    .game-header {{ text-align: center; padding: 10px 0; background: rgba(255, 255, 255, 0.1); backdrop-filter: blur(10px); }}
    .game-header h1 {{ color: white; font-size: 2rem; text-shadow: 2px 2px 4px rgba(0,0,0,0.3); }}
    .landscape-container {{ flex: 1; display: flex; align-items: center; justify-content: center; margin: 10px; background: rgba(255, 255, 255, 0.95); border-radius: 15px; box-shadow: 0 8px 32px rgba(0,0,0,0.1); backdrop-filter: blur(10px); border: 1px solid rgba(255, 255, 255, 0.2); overflow: hidden; position: relative; }}
    .game-controls {{ display: flex; justify-content: center; align-items: center; gap: 15px; padding: 15px; background: rgba(0, 0, 0, 0.8); backdrop-filter: blur(10px); flex-wrap: wrap; }}
    .game-controls button {{ padding: 12px 24px; font-size: 14px; font-weight: bold; border: none; border-radius: 25px; cursor: pointer; background: linear-gradient(45deg, #4CAF50, #45a049); color: white; transition: all 0.3s ease; box-shadow: 0 4px 15px rgba(76, 175, 80, 0.3); text-transform: uppercase; letter-spacing: 1px; }}
    .game-controls button:hover {{ transform: translateY(-2px); box-shadow: 0 6px 20px rgba(76, 175, 80, 0.4); }}
    .game-controls button:disabled {{ background: linear-gradient(45deg, #cccccc, #999999); cursor: not-allowed; transform: none; box-shadow: none; }}
    .fullscreen-btn {{ background: linear-gradient(45deg, #2196F3, #1976D2) !important; box-shadow: 0 4px 15px rgba(33, 150, 243, 0.3) !important; }}
    .exit-fullscreen-btn {{ background: linear-gradient(45deg, #FF5722, #D84315) !important; box-shadow: 0 4px 15px rgba(255, 87, 34, 0.3) !important; }}
    * {{ -webkit-user-select: none; -moz-user-select: none; -ms-user-select: none; user-select: none; -webkit-touch-callout: none; -webkit-tap-highlight-color: transparent; }}
</style>
<div class="game-header"><h1>Game</h1></div>
<div class="landscape-container">
    <div style="position: absolute; top: 15px; left: 15px; background: rgba(0, 0, 0, 0.7); color: white; padding: 10px 15px; border-radius: 20px; font-weight: bold;" id="gameStatus">Ready to Play</div>
    <div style="position: absolute; top: 15px; right: 15px; background: rgba(0, 0, 0, 0.7); color: white; padding: 10px 15px; border-radius: 20px; font-weight: bold; font-size: 16px;">Score: <span id="scoreValue">0</span></div>
</div>
<div class="game-controls">
    <button id="startBtn" onclick="startGame()">Start</button>
    <button id="pauseBtn" onclick="pauseGame()" disabled>Pause</button>
    <button id="restartBtn" onclick="restartGame()">Restart</button>
    <button id="stopBtn" onclick="stopGame()" disabled>Stop</button>
    <button id="fullscreenBtn" onclick="enterFullscreen()" class="fullscreen-btn">Fullscreen</button>
    <button id="exitFullscreenBtn" onclick="exitFullscreen()" class="exit-fullscreen-btn" style="display: none;">Exit Fullscreen</button>
</div>
"""
                html_content = html_content[:body_end] + controls_html + html_content[body_end:]
    
    return html_content

def save_game_metadata(game_id, game_name, game_path):
    """Save metadata about the generated game"""
    metadata_file = os.path.join('static/games', 'games_metadata.json')
    
    # Load existing metadata if it exists
    if os.path.exists(metadata_file):
        with open(metadata_file, 'r') as f:
            try:
                games = json.load(f)
            except json.JSONDecodeError:
                games = []
    else:
        games = []
    
    # Add new game metadata
    games.append({
        'id': game_id,
        'name': game_name,
        'path': game_path,
        'created_at': os.path.getctime(game_path)
    })
    
    # Save updated metadata
    with open(metadata_file, 'w') as f:
        json.dump(games, f, indent=2)

def get_all_games():
    """Get a list of all generated games"""
    metadata_file = os.path.join('static/games', 'games_metadata.json')
    
    if not os.path.exists(metadata_file):
        # If metadata file doesn't exist yet, try to create it by scanning the directory
        games = []
        if os.path.exists('static/games'):
            for filename in os.listdir('static/games'):
                if filename.endswith('.html') and filename != 'games_metadata.json':
                    game_id = filename.replace('.html', '')
                    game_path = os.path.join('static/games', filename)
                    games.append({
                        'id': game_id,
                        'name': f"Game {game_id[:8]}",  # Use truncated ID as name
                        'path': game_path,
                        'created_at': os.path.getctime(game_path)
                    })
            
            # Save this generated metadata
            with open(metadata_file, 'w') as f:
                json.dump(games, f, indent=2)
    else:
        # Load existing metadata
        with open(metadata_file, 'r') as f:
            try:
                games = json.load(f)
            except json.JSONDecodeError:
                games = []
    
    # Sort games by creation date (newest first)
    games.sort(key=lambda x: x.get('created_at', 0), reverse=True)
    return games

if __name__ == '__main__':
    if not gemini_api_key:
        print("Warning: GEMINI_API_KEY environment variable not set.")
        print("Please set your Gemini API key using: export GEMINI_API_KEY='your-api-key'")
    
    # Use PORT environment variable for Cloud Run, fallback to 5000 for local development
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)