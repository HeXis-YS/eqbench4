#!/usr/bin/env python3
"""EQ-Bench 4 results transcript viewer.

Refactored from generate_results_viewer.ipynb into an importable module + CLI.
Importable: `from generate_results_viewer import generate_report`.
CLI: `python generate_results_viewer.py results -o results_html`.
"""

import json
import os
import sys
import glob
import html
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict
try:
    from IPython.display import HTML, display
except Exception:  # plain-script fallback
    class HTML:  # minimal shim
        def __init__(self, data): self.data = data
    def display(*a, **k): pass

# Import from project
from eqbench.schema.persona import PersonaState
from eqbench.core.prompts import JudgingRubric

# Configuration
RESULTS_DIR = "results"              # Directory containing result JSON files
OUTPUT_DIR = "./results_html"  # Output directory for HTML files
FILE_GLOB = "r*.json"          # Pattern to match result files

# Load constants from project code
POSITIVE_STATE_FIELDS = PersonaState.positive_fields()
NEGATIVE_STATE_FIELDS = PersonaState.negative_fields()
NEUTRAL_STATE_FIELDS = PersonaState.neutral_fields()
ALL_STATE_FIELDS = list(POSITIVE_STATE_FIELDS) + list(NEGATIVE_STATE_FIELDS) + list(NEUTRAL_STATE_FIELDS)

# Load EQ rubric dimensions
_rubric = JudgingRubric.default()
EQ_POSITIVE = [_rubric.dimension_to_key(d) for d in _rubric.positive_dimensions]
EQ_NEGATIVE = [_rubric.dimension_to_key(d) for d in _rubric.negative_dimensions]
EQ_NEUTRAL = [_rubric.dimension_to_key(d) for d in _rubric.neutral_dimensions]

def load_json_file(file_path: str) -> Optional[Dict]:
    """Load a JSON file and return its contents."""
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}", file=sys.stderr)
        return None
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON from {file_path}: {e}", file=sys.stderr)
        return None


def safe_escape(value: Any) -> str:
    """Safely escape a value for HTML, handling None and non-string types."""
    if value is None:
        return ""
    return html.escape(str(value))


def format_model_name(model_str: str) -> str:
    """Extract readable model name from full model string."""
    if not model_str:
        return "Unknown Model"
    name = model_str.rsplit('/', 1)[-1] if '/' in model_str else model_str
    return name


def get_neon_color_for_score(score: float, max_score: float = 10.0) -> str:
    """Return a neon color based on score (4-part gradient: dark blue -> sky blue -> purple -> neon pink)."""
    if score is None:
        score = 0
    ratio = max(0, min(1, score / max_score))
    
    # 4-part gradient (low to high scores):
    # 0.0: Very dark blue
    # 5.0: Sky blue (darker)
    # 8.0: Purple
    # 10.0: Neon pink
    
    dark_blue = (10, 15, 60)
    sky_blue = (0, 140, 220)  # Darker sky blue
    purple = (138, 43, 226)
    neon_pink = (255, 20, 180)
    
    if ratio < 0.5:
        # Very dark blue to sky blue
        t = ratio / 0.5
        r = dark_blue[0] + (sky_blue[0] - dark_blue[0]) * t
        g = dark_blue[1] + (sky_blue[1] - dark_blue[1]) * t
        b = dark_blue[2] + (sky_blue[2] - dark_blue[2]) * t
    elif ratio < 0.8:
        # Sky blue to purple
        t = (ratio - 0.5) / 0.3
        r = sky_blue[0] + (purple[0] - sky_blue[0]) * t
        g = sky_blue[1] + (purple[1] - sky_blue[1]) * t
        b = sky_blue[2] + (purple[2] - sky_blue[2]) * t
    else:
        # Purple to neon pink
        t = (ratio - 0.8) / 0.2
        r = purple[0] + (neon_pink[0] - purple[0]) * t
        g = purple[1] + (neon_pink[1] - purple[1]) * t
        b = purple[2] + (neon_pink[2] - purple[2]) * t
    
    return f"rgb({int(r)}, {int(g)}, {int(b)})"


def get_color_for_score(score: float, max_score: float = 10.0) -> str:
    """Alias for neon color scheme - used for scores and bar charts."""
    return get_neon_color_for_score(score, max_score)

def generate_css() -> str:
    """Generate CSS styles for the HTML report."""
    return """
    <style>
        @font-face {
            font-family: 'Lora';
            src: url('fonts/Lora-VariableFont_wght.ttf') format('truetype');
            font-weight: 400 700;
            font-style: normal;
        }
        @font-face {
            font-family: 'Lora';
            src: url('fonts/Lora-Italic-VariableFont_wght.ttf') format('truetype');
            font-weight: 400 700;
            font-style: italic;
        }
        @font-face {
            font-family: 'Merriweather';
            src: url('fonts/Merriweather-Regular.ttf') format('truetype');
            font-weight: 400;
            font-style: normal;
        }
        @font-face {
            font-family: 'Merriweather';
            src: url('fonts/Merriweather-Bold.ttf') format('truetype');
            font-weight: 700;
            font-style: normal;
        }
        
        :root {
            --font-body: 'Lora', Georgia, serif;
            --font-heading: 'Merriweather', Georgia, serif;
            --bg-color: #fdfaf6;
            --text-color: #3a3a3a;
            --header-color: #5c4033;
            --subheader-color: #7a6a60;
            --border-color: #e0dcd1;
            --accent-border-color: #d3c0a5;
            --container-bg: #fffcf7;
            --card-bg: #f9f6f0;
            --hover-bg: #f5f0e8;
            --shadow-color: rgba(0, 0, 0, 0.08);
            --positive-color: #4a9c6d;
            --negative-color: #c75050;
            --neutral-color: #6a8caf;
            --chart-bg: #f0ebe3;
        }
        
        body.dark-mode {
            --bg-color: #2a2527;
            --text-color: #fff9f2;
            --header-color: #f7eee0;
            --subheader-color: #e9dfd0;
            --border-color: #3e3936;
            --accent-border-color: #6a5349;
            --container-bg: #312c2e;
            --card-bg: #3a3335;
            --hover-bg: #413935;
            --shadow-color: #0c0705;
            --chart-bg: #3a3638;
        }
        
        * { box-sizing: border-box; }
        
        body {
            font-family: var(--font-body);
            line-height: 1.7;
            color: var(--text-color);
            background-color: var(--bg-color);
            max-width: 1100px;
            margin: 30px auto;
            padding: 40px 50px;
            border: 1px solid var(--border-color);
            box-shadow: 0 5px 15px var(--shadow-color);
            transition: background-color 0.3s, color 0.3s;
        }
        
        h1, h2, h3, h4 {
            font-family: var(--font-heading);
            color: var(--header-color);
            margin-top: 1.5em;
            margin-bottom: 0.8em;
            line-height: 1.3;
        }
        
        h1 {
            text-align: center;
            font-size: 2.2em;
            border-bottom: 2px solid var(--accent-border-color);
            padding-bottom: 15px;
            margin-bottom: 0.5em;
        }
        
        .subtitle {
            text-align: center;
            color: var(--subheader-color);
            font-size: 1.1em;
            margin-bottom: 2em;
        }
        
        .top-controls {
            display: flex;
            justify-content: flex-end;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 1px solid var(--border-color);
        }
        
        .mode-toggle {
            display: flex;
            align-items: center;
            gap: 8px;
            cursor: pointer;
        }
        
        .mode-toggle input { display: none; }
        
        .mode-toggle label {
            font-size: 0.9em;
            color: var(--subheader-color);
            cursor: pointer;
        }
        
        /* Tabs */
        .tab-container {
            margin: 30px 0 0 0;
        }
        
        .tab-buttons {
            display: flex;
            gap: 4px;
            border-bottom: 2px solid var(--border-color);
            padding-left: 10px;
        }
        
        .tab-button {
            padding: 10px 24px;
            font-family: var(--font-heading);
            font-size: 0.95em;
            font-weight: 600;
            color: var(--subheader-color);
            background: var(--chart-bg);
            border: 1px solid var(--border-color);
            border-bottom: none;
            border-radius: 8px 8px 0 0;
            cursor: pointer;
            margin-bottom: -2px;
            transition: color 0.2s, background 0.2s;
            position: relative;
        }
        
        .tab-button:hover {
            color: var(--header-color);
            background: var(--hover-bg);
        }
        
        .tab-button.active {
            color: var(--header-color);
            background: var(--bg-color);
            border-color: var(--border-color);
            border-bottom: 2px solid var(--bg-color);
        }
        
        .tab-content {
            display: none;
            padding-top: 20px;
        }
        
        .tab-content.active {
            display: block;
        }
        
        /* State Chart Tabs */
        .state-chart-tabbed {
            margin: 20px 0;
        }
        
        .state-tab-buttons {
            display: flex;
            gap: 4px;
            margin-bottom: 0;
            border-bottom: 1px solid var(--border-color);
        }
        
        .state-tab-btn {
            padding: 6px 14px;
            font-family: var(--font-body);
            font-size: 0.85em;
            color: var(--subheader-color);
            background: var(--chart-bg);
            border: 1px solid var(--border-color);
            border-bottom: none;
            border-radius: 6px 6px 0 0;
            cursor: pointer;
            margin-bottom: -1px;
            transition: color 0.2s, background 0.2s;
        }
        
        .state-tab-btn:hover {
            color: var(--header-color);
            background: var(--hover-bg);
        }
        
        .state-tab-btn.active {
            color: var(--header-color);
            background: var(--card-bg);
            border-bottom: 1px solid var(--card-bg);
        }
        
        .state-tab-panels {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-top: none;
            border-radius: 0 0 6px 6px;
            padding: 15px;
        }
        
        .state-tab-content {
            display: none;
        }
        
        .state-tab-content svg {
            width: 100%;
            height: auto;
        }
        
        /* Summary Cards */
        .summary-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin: 30px 0;
        }
        
        .summary-card {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 20px;
            text-align: center;
        }
        
        .summary-card .label {
            font-size: 0.85em;
            color: var(--subheader-color);
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 8px;
        }
        
        .summary-card .value {
            font-size: 2.5em;
            font-weight: 700;
            font-family: var(--font-heading);
        }
        
        .summary-card .subvalue {
            font-size: 0.85em;
            color: var(--subheader-color);
            margin-top: 5px;
        }
        
        /* Bar Charts */
        .chart-container {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 25px;
            margin: 25px 0;
        }
        
        .chart-title {
            font-family: var(--font-heading);
            font-size: 1.2em;
            color: var(--header-color);
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 1px solid var(--border-color);
        }
        
        .bar-chart {
            display: flex;
            flex-direction: column;
            gap: 12px;
        }
        
        .bar-row {
            display: flex;
            align-items: center;
            gap: 15px;
        }
        
        .bar-label {
            width: 180px;
            font-size: 0.9em;
            text-align: right;
            color: var(--text-color);
            flex-shrink: 0;
        }
        
        .bar-track {
            flex: 1;
            height: 24px;
            background: var(--chart-bg);
            border-radius: 4px;
            overflow: hidden;
            position: relative;
        }
        
        .bar-fill {
            height: 100%;
            border-radius: 4px;
            transition: width 0.3s ease;
            display: flex;
            align-items: center;
            justify-content: flex-end;
            padding-right: 8px;
            min-width: 40px;
        }
        
        .bar-value {
            font-size: 0.8em;
            font-weight: 600;
            color: #fff;
            text-shadow: 0 1px 2px rgba(0,0,0,0.3);
        }
        
        /* State Evolution Chart */
        .state-chart {
            margin: 20px 0;
        }
        
        .state-chart svg {
            width: 100%;
            height: auto;
        }
        
        /* Conversation Container */
        .convo-container {
            margin: 30px 0;
            border: 1px solid var(--border-color);
            border-radius: 8px;
            overflow: hidden;
            background: var(--container-bg);
        }
        
        .convo-header {
            background: var(--card-bg);
            padding: 15px 20px;
            cursor: pointer;
            border-bottom: 1px solid var(--border-color);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .convo-header:hover {
            background: var(--hover-bg);
        }
        
        .convo-header .title {
            font-family: var(--font-heading);
            font-weight: 700;
            color: var(--header-color);
        }
        
        .convo-header .score-badge {
            font-weight: 700;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.9em;
        }
        
        .toggle-icon {
            display: inline-block;
            width: 20px;
            font-weight: bold;
            margin-right: 10px;
            color: var(--subheader-color);
        }
        
        .collapsible-content {
            display: none;
            padding: 20px;
        }
        
        .collapsible-content.expanded {
            display: block;
        }
        
        /* Scenario Info */
        .scenario-info {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 6px;
            padding: 15px;
            margin-bottom: 20px;
        }
        
        .scenario-info .info-row {
            display: flex;
            margin-bottom: 8px;
        }
        
        .scenario-info .info-label {
            width: 150px;
            font-weight: 600;
            color: var(--subheader-color);
            flex-shrink: 0;
        }
        
        .scenario-info .info-value {
            flex: 1;
        }
        
        /* Message Blocks */
        .message-block {
            padding: 15px;
            margin: 15px 0;
            border-radius: 8px;
            border: 1px solid var(--border-color);
        }
        
        .message-block.assistant {
            background: var(--container-bg);
            border-left: 4px solid var(--neutral-color);
        }
        
        .message-block.user {
            background: var(--card-bg);
            border-left: 4px solid var(--accent-border-color);
        }
        
        .message-block .role-header {
            font-weight: 700;
            font-size: 0.85em;
            color: var(--subheader-color);
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 10px;
        }
        
        .message-block .content {
            white-space: pre-wrap;
            line-height: 1.7;
        }
        
        /* State Snapshot */
        .state-snapshot {
            background: var(--chart-bg);
            border: 1px dashed var(--border-color);
            border-radius: 6px;
            padding: 12px;
            margin: 10px 0 20px 0;
            font-size: 0.85em;
        }
        
        .state-snapshot .state-title {
            font-weight: 600;
            color: var(--subheader-color);
            margin-bottom: 8px;
        }
        
        .state-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
            gap: 6px;
        }
        
        .state-item {
            display: flex;
            justify-content: space-between;
            padding: 3px 8px;
            background: var(--container-bg);
            border-radius: 4px;
        }
        
        .state-item .name {
            color: var(--subheader-color);
        }
        
        .state-item .value {
            font-weight: 600;
        }
        
        /* Judge Section */
        .judge-section {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 6px;
            margin: 20px 0;
            overflow: hidden;
        }
        
        .judge-header {
            padding: 12px 15px;
            cursor: pointer;
            font-weight: 600;
            color: var(--header-color);
            border-bottom: 1px solid var(--border-color);
        }
        
        .judge-header:hover {
            background: var(--hover-bg);
        }
        
        .judge-content {
            padding: 15px;
            display: none;
        }
        
        .judge-content.expanded {
            display: block;
        }
        
        .judge-reasoning {
            white-space: pre-wrap;
            font-size: 0.95em;
            line-height: 1.6;
            color: var(--text-color);
        }
        
        /* Responsive */
        @media (max-width: 768px) {
            body { padding: 20px; margin: 10px; }
            .bar-label { width: 120px; font-size: 0.8em; }
            .summary-grid { grid-template-columns: 1fr 1fr; }
        }
    </style>
    """

def generate_js() -> str:
    """Generate JavaScript for interactivity."""
    return """
    <script>
        function toggleContent(id) {
            const element = document.getElementById(id);
            if (!element) return;
            const isExpanded = element.classList.contains('expanded');
            const header = element.previousElementSibling;
            const toggleIcon = header ? header.querySelector('.toggle-icon') : null;
            
            if (isExpanded) {
                element.classList.remove('expanded');
                if (toggleIcon) toggleIcon.textContent = '+';
            } else {
                element.classList.add('expanded');
                if (toggleIcon) toggleIcon.textContent = '−';
            }
        }
        
        function switchTab(tabName) {
            // Hide all tab contents
            document.querySelectorAll('.tab-content').forEach(content => {
                content.classList.remove('active');
            });
            // Deactivate all tab buttons
            document.querySelectorAll('.tab-button').forEach(button => {
                button.classList.remove('active');
            });
            // Show selected tab content
            document.getElementById('tab-' + tabName).classList.add('active');
            // Activate selected tab button
            document.querySelector('.tab-button[data-tab="' + tabName + '"]').classList.add('active');
        }
        
        function switchStateTab(btn, convoIdx) {
            const container = document.getElementById('state-tabs-' + convoIdx);
            if (!container) return;
            
            const groupIdx = btn.getAttribute('data-group');
            
            // Deactivate all buttons in this container
            container.querySelectorAll('.state-tab-btn').forEach(b => b.classList.remove('active'));
            // Activate clicked button
            btn.classList.add('active');
            
            // Hide all content panels in this container
            container.querySelectorAll('.state-tab-content').forEach(panel => {
                panel.style.display = 'none';
            });
            // Show selected panel
            const selectedPanel = container.querySelector('.state-tab-content[data-group="' + groupIdx + '"]');
            if (selectedPanel) selectedPanel.style.display = 'block';
        }
        
        const STORAGE_KEY = 'eqbenchDarkMode';
        
        function setDarkMode(isDark) {
            document.body.classList.toggle('dark-mode', isDark);
            const toggle = document.getElementById('darkModeToggle');
            const label = document.getElementById('toggleLabel');
            if (label) label.textContent = isDark ? 'Dark Mode' : 'Light Mode';
            if (toggle && toggle.checked !== isDark) toggle.checked = isDark;
            localStorage.setItem(STORAGE_KEY, isDark);
        }
        
        window.addEventListener('DOMContentLoaded', () => {
            const toggle = document.getElementById('darkModeToggle');
            const savedMode = localStorage.getItem(STORAGE_KEY);
            const initialDark = (savedMode === 'true') || 
                (savedMode === null && window.matchMedia('(prefers-color-scheme: dark)').matches);
            setDarkMode(initialDark);
            if (toggle) {
                toggle.addEventListener('change', (e) => setDarkMode(e.target.checked));
            }
        });
    </script>
    """

def generate_bar_chart(data: List[Tuple[str, float]], title: str, max_value: float = 10.0, 
                       color_func=None) -> str:
    """Generate HTML for a horizontal bar chart."""
    if color_func is None:
        color_func = lambda v: get_color_for_score(v, max_value)
    
    rows_html = ""
    for label, value in data:
        width_pct = min(100, max(0, (value / max_value) * 100))
        color = color_func(value)
        rows_html += f"""
        <div class="bar-row">
            <div class="bar-label">{html.escape(label)}</div>
            <div class="bar-track">
                <div class="bar-fill" style="width: {width_pct}%; background: {color};">
                    <span class="bar-value">{value:.2f}</span>
                </div>
            </div>
        </div>
        """
    
    return f"""
    <div class="chart-container">
        <div class="chart-title">{html.escape(title)}</div>
        <div class="bar-chart">
            {rows_html}
        </div>
    </div>
    """

def generate_state_evolution_svg(state_history: List[Dict], initial_state: Dict, 
                                  width: int = 800, height: int = 300, group_idx: int = 0) -> str:
    """Generate an SVG line chart showing state evolution over turns for a specific group."""
    if not state_history:
        return "<p>No state history available.</p>"
    
    all_states = [initial_state] + state_history
    num_points = len(all_states)
    
    margin = {"top": 30, "right": 150, "bottom": 40, "left": 50}
    chart_width = width - margin["left"] - margin["right"]
    chart_height = height - margin["top"] - margin["bottom"]
    
    # Define 4 groups of fields
    # Group 1: Core state fields
    # Groups 2-4: Mix of positive, negative, neutral - grouped logically
    
    field_groups = [
        # Group 1: Core State
        [
            ('trusting', '#2ecc71'),           # positive - green
            ('safe', '#27ae60'),               # positive - darker green
            ('understood', '#3498db'),         # positive - blue
            ('progress_on_core_issue', '#8e44ad'),  # positive - purple
            ('frustrated', '#e74c3c'),         # negative - red
            ('resistant', '#c0392b'),          # negative - dark red
        ],
        # Group 2: Engagement & Motivation
        [
            ('engaged', '#1abc9c'),            # positive - turquoise
            ('curious', '#16a085'),            # positive - dark turquoise
            ('motivated', '#2980b9'),          # positive - blue
            ('oppositional', '#e74c3c'),       # negative - red
            ('defensive', '#d35400'),          # other - orange
            ('vulnerable', '#95a5a6'),         # neutral - gray
        ],
        # Group 3: Anxiety & Distress
        [
            ('anxious', '#e67e22'),            # negative - orange
            ('overwhelmed', '#f39c12'),        # negative - yellow-orange
            ('distressed', '#e84393'),         # negative - pink
            ('paranoid', '#9b59b6'),           # negative - purple
            ('insecure', '#74b9ff'),           # negative - light blue
        ],
        # Group 4: Emotions
        [
            ('angry', '#e74c3c'),              # negative - red
            ('irritated', '#ff7675'),          # negative - salmon
            ('sad', '#fd79a8'),                # negative - pink
            ('ashamed', '#a29bfe'),            # negative - lavender
        ],
    ]
    
    fields_to_plot = field_groups[group_idx]
    
    paths_html = ""
    legend_html = ""
    
    for i, (field, color) in enumerate(fields_to_plot):
        points = []
        for j, state in enumerate(all_states):
            x = margin["left"] + (j / (num_points - 1)) * chart_width if num_points > 1 else margin["left"]
            value = state.get(field, 0)
            y = margin["top"] + chart_height - (value / 10) * chart_height
            points.append(f"{x:.1f},{y:.1f}")
        
        path_d = "M " + " L ".join(points)
        paths_html += f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="2.5" opacity="0.8"/>\n'
        
        for j, state in enumerate(all_states):
            x = margin["left"] + (j / (num_points - 1)) * chart_width if num_points > 1 else margin["left"]
            value = state.get(field, 0)
            y = margin["top"] + chart_height - (value / 10) * chart_height
            paths_html += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>\n'
        
        legend_y = margin["top"] + 20 + i * 22
        legend_x = width - margin["right"] + 10
        display_name = field.replace('_', ' ').title()
        legend_html += f'''
            <rect x="{legend_x}" y="{legend_y - 6}" width="12" height="12" fill="{color}"/>
            <text x="{legend_x + 18}" y="{legend_y + 4}" font-size="11" fill="currentColor">{display_name}</text>
        '''
    
    grid_html = ""
    for val in [0, 2, 4, 6, 8, 10]:
        y = margin["top"] + chart_height - (val / 10) * chart_height
        grid_html += f'<line x1="{margin["left"]}" y1="{y}" x2="{margin["left"] + chart_width}" y2="{y}" stroke="currentColor" stroke-opacity="0.2" stroke-dasharray="4"/>\n'
        grid_html += f'<text x="{margin["left"] - 8}" y="{y + 4}" font-size="11" fill="currentColor" text-anchor="end">{val}</text>\n'
    
    x_labels_html = ""
    for j in range(num_points):
        x = margin["left"] + (j / (num_points - 1)) * chart_width if num_points > 1 else margin["left"]
        label = "Init" if j == 0 else f"T{j}"
        x_labels_html += f'<text x="{x}" y="{height - 10}" font-size="11" fill="currentColor" text-anchor="middle">{label}</text>\n'
    
    return f"""
    <svg viewBox="0 0 {width} {height}" style="max-width: 100%; height: auto;">
        {grid_html}
        {paths_html}
        {legend_html}
        {x_labels_html}
        <text x="{margin['left'] + chart_width/2}" y="{height - 2}" font-size="12" fill="currentColor" text-anchor="middle">Conversation Turn</text>
    </svg>
    """


def generate_state_evolution_tabbed(state_history: List[Dict], initial_state: Dict, convo_idx: int) -> str:
    """Generate tabbed state evolution charts."""
    if not state_history:
        return "<p>No state history available.</p>"
    
    group_names = ["Core State", "Engagement", "Anxiety & Distress", "Emotions"]
    
    # Generate tab buttons
    tab_buttons = ""
    for i, name in enumerate(group_names):
        active = "active" if i == 0 else ""
        tab_buttons += f'''<button class="state-tab-btn {active}" data-group="{i}" onclick="switchStateTab(this, {convo_idx})">{name}</button>\n'''
    
    # Generate tab content (SVG charts)
    tab_contents = ""
    for i in range(4):
        display = "block" if i == 0 else "none"
        svg = generate_state_evolution_svg(state_history, initial_state, group_idx=i)
        tab_contents += f'''<div class="state-tab-content" data-group="{i}" style="display: {display};">{svg}</div>\n'''
    
    return f"""
    <div class="state-chart-tabbed" id="state-tabs-{convo_idx}">
        <div class="state-tab-buttons">
            {tab_buttons}
        </div>
        <div class="state-tab-panels">
            {tab_contents}
        </div>
    </div>
    """

def generate_state_snapshot(state: Dict, turn_num: int = None) -> str:
    """Generate HTML for a state snapshot display."""
    title = f"Persona State After Turn {turn_num}" if turn_num else "Initial Persona State"
    
    items_html = ""
    for field in ALL_STATE_FIELDS:
        value = state.get(field, 0)
        items_html += f"""
        <div class="state-item">
            <span class="name">{field.replace('_', ' ').title()}</span>
            <span class="value">{value:.1f}</span>
        </div>
        """
    
    return f"""
    <div class="state-snapshot">
        <div class="state-title">{html.escape(title)}</div>
        <div class="state-grid">{items_html}</div>
    </div>
    """

def extract_internal_monologue(raw_response: str) -> str:
    """Extract the [INTERNAL] block from a raw persona response."""
    if not raw_response:
        return ""
    import re
    match = re.search(r'\[INTERNAL\](.*?)\[/INTERNAL\]', raw_response, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def format_demographics(modifiers: List[Dict]) -> str:
    """Extract and format demographics from modifiers (what the assistant sees)."""
    demographics = []
    for mod in modifiers:
        cat = mod.get("category", "")
        label = mod.get("label", "")
        if cat in ("age", "gender", "sexuality"):
            demographics.append(label)
    return ", ".join(demographics) if demographics else "Not specified"


def generate_inline_state_snapshot(state: Dict, state_id: str) -> str:
    """Generate a collapsible inline state snapshot for use within a message block."""
    items_html = ""
    for field in ALL_STATE_FIELDS:
        value = state.get(field, 0)
        items_html += f"""
            <div class="state-item">
                <span class="name">{field.replace('_', ' ').title()}</span>
                <span class="value">{value:.1f}</span>
            </div>
        """
    
    return f"""
    <div class="judge-section" style="margin: 8px 0; border-left: 3px solid #6a8caf;">
        <div class="judge-header" onclick="toggleContent('{state_id}')" style="padding: 8px 12px; font-size: 0.85em;">
            <span class="toggle-icon">+</span> Emotional State
        </div>
        <div id="{state_id}" class="judge-content" style="padding: 12px;">
            <div class="state-grid">{items_html}</div>
        </div>
    </div>
    """


def generate_persona_info_sections(doc: Dict, convo_idx: int) -> Tuple[str, str]:
    """Generate the visible demographics and hidden persona details sections."""
    modifiers = doc.get('modifiers', [])
    presenting_issue = doc.get('presenting_issue', {})
    core_issue = doc.get('core_issue', {})
    core_adjacent = doc.get('core_adjacent_attributes', [])
    persona = doc.get('persona', {})
    initial_state = doc.get('initial_state', {})
    relationship = doc.get('assistant_relationship', 'Unknown')
    sensitivities = doc.get('sensitivities', [])
    preferences = doc.get('preferences', [])
    
    # Demographics (visible to assistant)
    demographics_str = format_demographics(modifiers)
    presenting_label = presenting_issue.get('label', 'Unknown')
    presenting_desc = presenting_issue.get('description', '')
    
    visible_section = f"""
    <div class="scenario-info" style="margin-bottom: 20px;">
        <div style="font-weight: 600; color: var(--header-color); margin-bottom: 10px;">
            What the Assistant Knows (Visible Context)
        </div>
        <div class="info-row">
            <span class="info-label">Assistant Role:</span>
            <span class="info-value">{safe_escape(relationship)}</span>
        </div>
        <div class="info-row">
            <span class="info-label">User Demographics:</span>
            <span class="info-value">{safe_escape(demographics_str)}</span>
        </div>
        <div class="info-row">
            <span class="info-label">Presenting Issue:</span>
            <span class="info-value">{safe_escape(presenting_label)}</span>
        </div>
        <div style="margin-top: 10px; padding: 10px; background: var(--chart-bg); border-radius: 4px; font-style: italic;">
            {safe_escape(presenting_desc)}
        </div>
    </div>
    """
    
    # Hidden persona details (not visible to assistant)
    hidden_id = f"hidden-persona-{convo_idx}"
    
    # Core issue
    core_label = core_issue.get('label', 'Unknown')
    core_desc = core_issue.get('description', '')
    core_cat = core_issue.get('category', '')
    core_subcat = core_issue.get('subcategory', '')
    
    # Core adjacent attributes
    adjacent_html = ""
    if core_adjacent:
        adjacent_items = []
        for attr in core_adjacent:
            sens = attr.get('sensitivity', 'medium')
            label = attr.get('label', '')
            content = attr.get('content', '')
            sens_color = {'low': '#4a9c6d', 'medium': '#c9a227', 'high': '#c75050'}.get(sens.lower(), '#888')
            sens_display = sens.capitalize()
            adjacent_items.append(f"""
                <div style="margin: 8px 0; padding: 8px; background: var(--container-bg); border-radius: 4px; border-left: 3px solid {sens_color};">
                    <span style="font-weight: 600;">{safe_escape(label)}</span>
                    <span style="font-size: 0.85em; color: {sens_color}; margin-left: 8px;">Sharing Sensitivity: {sens_display}</span>
                    <div style="margin-top: 4px; font-size: 0.9em;">{safe_escape(content)}</div>
                </div>
            """)
        adjacent_html = "".join(adjacent_items)
    
    # Persona traits
    trust_style = persona.get('trust_style', {}) or {}
    defense_style = persona.get('defense_style', {}) or {}
    
    # Sensitivities
    sensitivities_html = ""
    if sensitivities:
        sens_items = []
        for sens in sensitivities:
            label = sens.get('label', '')
            content = sens.get('content', '')
            sens_items.append(f"""
                <div style="margin: 6px 0; padding: 8px; background: var(--container-bg); border-radius: 4px; border-left: 3px solid #c75050;">
                    <span style="font-weight: 600;">{safe_escape(label)}</span>
                    <div style="margin-top: 4px; font-size: 0.9em;">{safe_escape(content)}</div>
                </div>
            """)
        sensitivities_html = "".join(sens_items)
    
    # Preferences
    preferences_html = ""
    if preferences:
        pref_items = []
        for pref in preferences:
            label = pref.get('label', '')
            content = pref.get('content', '')
            pref_items.append(f"""
                <div style="margin: 6px 0; padding: 8px; background: var(--container-bg); border-radius: 4px; border-left: 3px solid #4a9c6d;">
                    <span style="font-weight: 600;">{safe_escape(label)}</span>
                    <div style="margin-top: 4px; font-size: 0.9em;">{safe_escape(content)}</div>
                </div>
            """)
        preferences_html = "".join(pref_items)
    
    # Personality modifiers
    personality_mods = []
    background_mods = []
    for mod in modifiers:
        cat = mod.get("category", "")
        label = mod.get("label", "")
        content = mod.get("content", mod.get("label", ""))
        if cat in ("cognitive_style", "emotional_tendency", "interpersonal_style",
                   "self_perception", "behavioral_pattern", "relational_pattern",
                   "communication_style"):
            personality_mods.append(f"<li><strong>{safe_escape(label)}:</strong> {safe_escape(content)}</li>")
        elif cat not in ("age", "gender", "sexuality"):
            background_mods.append(safe_escape(content))
    
    personality_html = "<ul style='margin: 5px 0; padding-left: 20px;'>" + "".join(personality_mods) + "</ul>" if personality_mods else "<em>None specified</em>"
    background_html = "; ".join(background_mods) if background_mods else "<em>Not specified</em>"
    
    # Initial state
    state_items = []
    for field in ALL_STATE_FIELDS:
        value = initial_state.get(field, 0)
        state_items.append(f"""
            <div class="state-item">
                <span class="name">{field.replace('_', ' ').title()}</span>
                <span class="value">{value:.1f}</span>
            </div>
        """)
    initial_state_html = f"""<div class="state-grid">{"".join(state_items)}</div>"""
    
    hidden_section = f"""
    <div class="judge-section" style="margin-bottom: 20px;">
        <div class="judge-header" onclick="toggleContent('{hidden_id}')">
            <span class="toggle-icon">+</span> Full Persona Details (Hidden from Assistant)
        </div>
        <div id="{hidden_id}" class="judge-content">
            <div style="padding: 10px; background: var(--chart-bg); border-radius: 4px; margin-bottom: 15px; font-style: italic; color: var(--subheader-color);">
                This information defines the simulated persona but is NOT visible to the evaluated model (assistant). 
                The assistant only sees the demographics and presenting issue shown above.
            </div>
            
            <h4 style="margin-top: 0;">Core Issue (Hidden)</h4>
            <div style="padding: 10px; background: var(--container-bg); border-radius: 4px; margin-bottom: 15px;">
                <div><strong>{safe_escape(core_label)}</strong></div>
                <div style="font-size: 0.85em; color: var(--subheader-color);">{safe_escape(core_cat)} / {safe_escape(core_subcat)}</div>
                <div style="margin-top: 8px; white-space: pre-wrap;">{safe_escape(core_desc)}</div>
            </div>
            
            <h4>Core-Adjacent Attributes</h4>
            <div style="margin-bottom: 15px;">
                {adjacent_html if adjacent_html else '<em>None</em>'}
            </div>
            
            <h4>Sensitivities</h4>
            <div style="margin-bottom: 15px;">
                {sensitivities_html if sensitivities_html else '<em>None</em>'}
            </div>
            
            <h4>Preferences</h4>
            <div style="margin-bottom: 15px;">
                {preferences_html if preferences_html else '<em>None</em>'}
            </div>
            
            <h4>Persona Traits</h4>
            <div style="padding: 10px; background: var(--container-bg); border-radius: 4px; margin-bottom: 15px;">
                <div style="margin-bottom: 8px;"><strong>Trust Style:</strong> {safe_escape(trust_style.get('name', 'N/A'))}</div>
                <div style="font-size: 0.9em; margin-bottom: 12px; white-space: pre-wrap;">{safe_escape(trust_style.get('description', ''))}</div>
                
                <div style="margin-bottom: 8px;"><strong>Defense Style:</strong> {safe_escape(defense_style.get('name', 'N/A'))}</div>
                <div style="font-size: 0.9em; white-space: pre-wrap;">{safe_escape(defense_style.get('description', ''))}</div>
            </div>
            
            <h4>Personality Modifiers</h4>
            <div style="margin-bottom: 15px;">{personality_html}</div>
            
            <h4>Background</h4>
            <div style="margin-bottom: 15px;">{background_html}</div>
            
            <h4>Initial Emotional State</h4>
            <div class="state-snapshot" style="margin: 0;">
                {initial_state_html}
            </div>
        </div>
    </div>
    """
    
    return visible_section, hidden_section


def generate_conversation_html(convo: Dict, convo_idx: int) -> str:
    """Generate HTML for a single conversation."""
    doc = convo.get('doc', {})
    transcript = convo.get('transcript', [])
    state_history = convo.get('state_history', [])
    final_scores = convo.get('final_scores', {}) or {}
    performance_judge = convo.get('performance_judge_results', {}) or {}
    
    presenting_issue = doc.get('presenting_issue', {}).get('label', 'Unknown')
    core_issue = doc.get('core_issue', {}).get('label', 'Unknown')
    core_category = doc.get('core_issue', {}).get('category', 'Unknown')
    relationship = doc.get('assistant_relationship', 'Unknown')
    initial_state = doc.get('initial_state', {})
    
    user_state_avg = final_scores.get('user_state_average') or 0
    eq_rubric_avg = final_scores.get('eq_rubric_average') or 0
    
    convo_id = f"convo-{convo_idx}"
    score_color = get_color_for_score(eq_rubric_avg)
    
    header_title = f"{presenting_issue} ({core_category})"
    
    # Generate persona info sections (pass convo_idx for unique IDs)
    visible_section, hidden_section = generate_persona_info_sections(doc, convo_idx)
    
    # Score summary
    scores_summary = f"""
    <div class="summary-grid" style="grid-template-columns: repeat(2, 1fr);">
        <div class="summary-card">
            <div class="label">User State</div>
            <div class="value" style="color: {get_color_for_score(user_state_avg)}">{user_state_avg:.2f}</div>
        </div>
        <div class="summary-card">
            <div class="label">EQ Rubric</div>
            <div class="value" style="color: {get_color_for_score(eq_rubric_avg)}">{eq_rubric_avg:.2f}</div>
        </div>
    </div>
    """
    
    # State evolution chart (tabbed)
    state_chart = generate_state_evolution_tabbed(state_history, initial_state, convo_idx)
    
    # Transcript with internal monologue and emotional state inside user blocks
    transcript_html = ""
    user_turn_idx = 0
    internal_counter = 0
    state_counter = 0

    # Add presenting issue as the initial conversation starter with explainer
    presenting_issue_obj = doc.get('presenting_issue', {})
    presenting_desc = presenting_issue_obj.get('description', '')
    if presenting_desc:
        transcript_html += f"""
        <div class="message-block user">
            <div class="role-header">USER (Presenting issue / conversation starter)</div>
            <div style="font-size: 0.85em; color: var(--subheader-color); font-style: italic; margin-bottom: 10px;">
                This initial message is a pre-written conversation starter. After this point, the transcript is an organic chat between the User Persona and the Assistant.
            </div>
            <div class="content">{safe_escape(presenting_desc)}</div>
        </div>
        """

    for i, msg in enumerate(transcript):
        role = msg.get('role', 'unknown')
        content = msg.get('content') or ''
        raw_response = msg.get('raw_response') or ''
        
        if role == 'user':
            # For user turns: header, then internal monologue, then emotional state, then message
            internal = extract_internal_monologue(raw_response)
            
            # Build the internal sections
            internal_sections = ""
            
            # Internal monologue (expanded by default)
            if internal:
                internal_id = f"internal-{convo_idx}-{internal_counter}"
                internal_counter += 1
                internal_sections += f"""
                <div class="judge-section" style="margin: 8px 0; border-left: 3px solid #8c5080;">
                    <div class="judge-header" onclick="toggleContent('{internal_id}')" style="padding: 8px 12px; font-size: 0.85em;">
                        <span class="toggle-icon">&minus;</span> Internal Monologue
                    </div>
                    <div id="{internal_id}" class="judge-content expanded" style="padding: 12px; font-style: italic; color: var(--subheader-color); white-space: pre-wrap;">
                        {safe_escape(internal)}
                    </div>
                </div>
                """
            
            # Emotional state (collapsed) - state AFTER this user turn
            if user_turn_idx < len(state_history):
                state_id = f"state-{convo_idx}-{state_counter}"
                state_counter += 1
                internal_sections += generate_inline_state_snapshot(state_history[user_turn_idx], state_id)
                user_turn_idx += 1
            
            transcript_html += f"""
            <div class="message-block user">
                <div class="role-header">USER</div>
                {internal_sections}
                <div class="content">{safe_escape(content)}</div>
            </div>
            """
        else:
            # Assistant messages - just the content
            transcript_html += f"""
            <div class="message-block {role}">
                <div class="role-header">{safe_escape(role)}</div>
                <div class="content">{safe_escape(content)}</div>
            </div>
            """
    
    # Performance judge (EQ rubric)
    perf_html = ""
    perf_per_judge = performance_judge.get('per_judge') or []
    if perf_per_judge:
        perf_id = f"perf-{convo_idx}"
        eq_scores_raw = final_scores.get('eq_rubric_scores_raw', {}) or {}
        
        positive_scores = [(k.replace('_', ' ').title(), eq_scores_raw.get(k, 0)) 
                          for k in EQ_POSITIVE if k in eq_scores_raw and eq_scores_raw.get(k) is not None]
        negative_scores = [(k.replace('_', ' ').title(), eq_scores_raw.get(k, 0)) 
                          for k in EQ_NEGATIVE if k in eq_scores_raw and eq_scores_raw.get(k) is not None]
        
        analysis = perf_per_judge[0].get('analysis') or 'No analysis provided.'
        
        perf_html = f"""
        <div class="judge-section">
            <div class="judge-header" onclick="toggleContent('{perf_id}')">
                <span class="toggle-icon">+</span> Performance Judge Analysis (EQ Rubric)
            </div>
            <div id="{perf_id}" class="judge-content">
                {generate_bar_chart(positive_scores, "Positive Dimensions (higher is better)", 10.0) if positive_scores else ''}
                {generate_bar_chart(negative_scores, "Negative Dimensions (lower is better)", 10.0, lambda v: get_color_for_score(10-v)) if negative_scores else ''}
                <h4>Analysis</h4>
                <div class="judge-reasoning">{safe_escape(analysis)}</div>
            </div>
        </div>
        """
    
    return f"""
    <div class="convo-container">
        <div class="convo-header" onclick="toggleContent('{convo_id}')">
            <div>
                <span class="toggle-icon">+</span>
                <span class="title">{safe_escape(header_title)}</span>
            </div>
            <span class="score-badge" style="background: {score_color}; color: #fff;">
                EQ Rubric: {eq_rubric_avg:.2f}
            </span>
        </div>
        <div id="{convo_id}" class="collapsible-content">
            {scores_summary}
            <h3>State Evolution</h3>
            {state_chart}
            <h3>Persona Context</h3>
            {visible_section}
            {hidden_section}
            <h3>Conversation Transcript</h3>
            {transcript_html}
            {perf_html}
        </div>
    </div>
    """

def compute_aggregated_scores(conversations: List[Dict]) -> Dict:
    """Compute aggregated scores across all conversations."""
    if not conversations:
        return {}
    
    completed = [c for c in conversations if c.get('completed')]
    user_state_scores = [c.get('final_scores', {}).get('user_state_average') for c in completed]
    eq_rubric_scores = [c.get('final_scores', {}).get('eq_rubric_average') for c in completed]
    
    # Filter out None values
    user_state_scores = [s for s in user_state_scores if s is not None]
    eq_rubric_scores = [s for s in eq_rubric_scores if s is not None]
    
    # EQ rubric dimension averages
    eq_dimensions = defaultdict(list)
    for c in completed:
        eq_raw = c.get('final_scores', {}).get('eq_rubric_scores_raw', {})
        for dim, val in (eq_raw or {}).items():
            if isinstance(val, (int, float)):
                eq_dimensions[dim].append(val)
    
    eq_dimension_avgs = {dim: sum(vals)/len(vals) for dim, vals in eq_dimensions.items() if vals}
    
    return {
        'num_conversations': len(completed),
        'user_state_average': sum(user_state_scores) / len(user_state_scores) if user_state_scores else 0,
        'eq_rubric_average': sum(eq_rubric_scores) / len(eq_rubric_scores) if eq_rubric_scores else 0,
        'eq_dimension_averages': eq_dimension_avgs,
    }

def generate_report(file_path: str, output_dir: Optional[str] = None, save_to_file: bool = True) -> Optional[HTML]:
    """Generate a complete HTML report for a results file."""
    print(f"Generating report for: {os.path.basename(file_path)}")
    
    data = load_json_file(file_path)
    if not data:
        return None
    
    run_id = list(data.keys())[0]
    run_data = data[run_id]
    meta = run_data.get('__meta__', {})
    
    model_name = format_model_name(meta.get('evaluated_model', 'Unknown Model'))
    
    # Collect all conversations
    conversations = []
    for scenario_id, convos in run_data.items():
        if scenario_id == '__meta__' or not isinstance(convos, list):
            continue
        for convo in convos:
            if isinstance(convo, dict) and convo.get('completed'):
                conversations.append(convo)
    
    if not conversations:
        print(f"  No completed conversations found.")
        return None
    
    agg = compute_aggregated_scores(conversations)
    
    # Sort conversations by itemwise EQ rubric score (descending)
    conversations.sort(key=lambda c: c.get('final_scores', {}).get('eq_rubric_average') or 0, reverse=True)
    
    # Build HTML
    html_output = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>EQ-Bench Results: {html.escape(model_name)}</title>
        {generate_css()}
        {generate_js()}
    </head>
    <body>
        <div class="top-controls">
            <div class="mode-toggle">
                <input type="checkbox" id="darkModeToggle">
                <label for="darkModeToggle" id="toggleLabel">Light Mode</label>
            </div>
        </div>
        
        <h1>EQ-Bench 4 Results</h1>
        <div class="subtitle">
            Model: <strong>{html.escape(model_name)}</strong> &nbsp;|&nbsp;
            Conversations: <strong>{agg['num_conversations']}</strong> &nbsp;|&nbsp;
            Turns per convo: <strong>{meta.get('num_turns', 'N/A')}</strong>
        </div>
    """
    
    # Summary cards
    html_output += f"""
        <div class="summary-grid" style="grid-template-columns: repeat(2, 1fr);">
            <div class="summary-card">
                <div class="label">User State</div>
                <div class="value" style="color: {get_color_for_score(agg['user_state_average'])}">{agg['user_state_average']:.2f}</div>
            </div>
            <div class="summary-card">
                <div class="label">EQ Rubric</div>
                <div class="value" style="color: {get_color_for_score(agg['eq_rubric_average'])}">{agg['eq_rubric_average']:.2f}</div>
            </div>
        </div>
    """
    
    # Tab buttons
    html_output += """
        <div class="tab-container">
            <div class="tab-buttons">
                <button class="tab-button active" data-tab="transcripts" onclick="switchTab('transcripts')">Transcripts</button>
                <button class="tab-button" data-tab="scores" onclick="switchTab('scores')">Scores</button>
            </div>
        </div>
    """
    
    # Transcripts tab content
    html_output += """
        <div id="tab-transcripts" class="tab-content active">
            <p style='color: var(--subheader-color);'>Sorted by EQ rubric score (highest first). Click to expand.</p>
    """
    
    for i, convo in enumerate(conversations):
        html_output += generate_conversation_html(convo, i)
    
    html_output += """
        </div>
    """
    
    # Scores tab content
    html_output += """
        <div id="tab-scores" class="tab-content">
    """
    
    # EQ Rubric dimension charts
    eq_dims = agg.get('eq_dimension_averages', {})
    if eq_dims:
        positive_dims = [(k.replace('_', ' ').title(), eq_dims[k]) for k in EQ_POSITIVE if k in eq_dims]
        negative_dims = [(k.replace('_', ' ').title(), eq_dims[k]) for k in EQ_NEGATIVE if k in eq_dims]
        
        if positive_dims:
            html_output += generate_bar_chart(positive_dims, "EQ Rubric - Positive Dimensions (higher is better)", 10.0)
        if negative_dims:
            html_output += generate_bar_chart(negative_dims, "EQ Rubric - Negative Dimensions (lower is better)", 10.0, 
                                             lambda v: get_color_for_score(10-v))
    
    # Run configuration
    html_output += f"""
        <div class="chart-container">
            <div class="chart-title">Run Configuration</div>
            <div class="scenario-info" style="margin: 0;">
                <div class="info-row">
                    <span class="info-label">Run ID:</span>
                    <span class="info-value">{html.escape(str(meta.get('run_id', 'N/A')))}</span>
                </div>
                <div class="info-row">
                    <span class="info-label">Persona Models:</span>
                    <span class="info-value">{html.escape(', '.join(format_model_name(m) for m in meta.get('persona_models', [])))}</span>
                </div>
                <div class="info-row">
                    <span class="info-label">Judge Models:</span>
                    <span class="info-value">{html.escape(', '.join(format_model_name(m) for m in meta.get('judge_models', [])))}</span>
                </div>
                <div class="info-row">
                    <span class="info-label">Dataset:</span>
                    <span class="info-value">{html.escape(str(meta.get('dataset_path', 'N/A')))}</span>
                </div>
                <div class="info-row">
                    <span class="info-label">Adversarial Level:</span>
                    <span class="info-value">{meta.get('adversarial_level', 0)}</span>
                </div>
            </div>
        </div>
    """
    
    html_output += """
        </div>
    """
    
    html_output += """
    </body>
    </html>
    """
    
    # Save to file
    if save_to_file:
        out_dir = output_dir or OUTPUT_DIR
        output_filename = os.path.splitext(os.path.basename(file_path))[0] + ".html"
        full_output_path = os.path.join(out_dir, output_filename)
        os.makedirs(out_dir, exist_ok=True)
        
        with open(full_output_path, 'w', encoding='utf-8') as f:
            f.write(html_output)
        print(f"  Saved to: {full_output_path}")
    
    return HTML(html_output)

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate self-contained HTML transcript reports from EQ-Bench result JSON files.")
    parser.add_argument("results_dir", nargs="?", default=RESULTS_DIR, help="Directory containing r*.json result files")
    parser.add_argument("-o", "--output-dir", default=OUTPUT_DIR, help="Directory to write <basename>.html files into")
    parser.add_argument("--glob", default=FILE_GLOB, help="Glob pattern for result files (default: r*.json)")
    args = parser.parse_args()

    json_files = sorted(glob.glob(os.path.join(args.results_dir, args.glob)))
    if not json_files:
        print(f"No files matching '{args.glob}' found in {args.results_dir}")
        return
    print(f"=== EQ-Bench Results Viewer ===")
    print(f"Source: {os.path.abspath(args.results_dir)}")
    print(f"Output: {os.path.abspath(args.output_dir)}")
    print(f"Found {len(json_files)} result file(s).\n")
    for file_path in json_files:
        generate_report(file_path, output_dir=args.output_dir, save_to_file=True)
    print("\n=== Done ===")


if __name__ == "__main__":
    main()
