"""
generate_report.py
==================
Converts the Markdown project report into a beautiful HTML file
that can be easily printed as a PDF.
"""

import markdown
import os

def generate_html_report():
    md_file = "project_report.md"
    html_file = "project_report.html"
    
    if not os.path.exists(md_file):
        print(f"[ERROR] Could not find {md_file}")
        return
        
    with open(md_file, "r", encoding="utf-8") as f:
        md_text = f.read()
        
    # Convert markdown to HTML
    # We use tables and fenced code blocks extensions
    html_body = markdown.markdown(md_text, extensions=['tables', 'fenced_code'])
    
    # Wrap in a nice HTML template with basic academic CSS
    html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Project Report - Smart Village Brain Tumor Classification</title>
    <style>
        body {{
            font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 900px;
            margin: 0 auto;
            padding: 2rem;
        }}
        h1, h2, h3, h4 {{
            color: #2c3e50;
            margin-top: 1.5rem;
        }}
        h1 {{ border-bottom: 2px solid #eee; padding-bottom: 0.5rem; }}
        h2 {{ border-bottom: 1px solid #eee; padding-bottom: 0.3rem; }}
        table {{
            border-collapse: collapse;
            width: 100%;
            margin: 1.5rem 0;
            font-size: 0.95rem;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }}
        th {{ background-color: #f8f9fa; color: #333; }}
        tr:nth-child(even) {{ background-color: #f9f9f9; }}
        img {{
            max-width: 100%;
            height: auto;
            display: block;
            margin: 1.5rem auto;
            border: 1px solid #ddd;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        blockquote {{
            background: #f9f9f9;
            border-left: 5px solid #ccc;
            margin: 1.5em 10px;
            padding: 0.5em 10px;
        }}
        code {{ background: #f4f4f4; padding: 2px 5px; border-radius: 3px; font-family: monospace; }}
        pre {{ background: #f4f4f4; padding: 15px; border-radius: 5px; overflow-x: auto; }}
        pre code {{ background: none; padding: 0; }}
        
        @media print {{
            body {{ max-width: 100%; padding: 0; }}
            table, img {{ page-break-inside: avoid; }}
            h2, h3 {{ page-break-after: avoid; }}
        }}
    </style>
</head>
<body>
    {html_body}
</body>
</html>
"""
    
    with open(html_file, "w", encoding="utf-8") as f:
        f.write(html_template)
        
    print(f"[SUCCESS] Successfully generated {html_file}")
    print("          Open it in Google Chrome and press Ctrl+P to save as PDF.")

if __name__ == "__main__":
    generate_html_report()
