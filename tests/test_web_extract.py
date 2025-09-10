from __future__ import annotations

from research_ast.web.extract import clean_html_to_text


def test_clean_html_to_text_removes_noise_and_collapses_whitespace():
    html = """
    <html>
      <head>
        <style>body {color: red}</style>
        <script>console.log('x')</script>
      </head>
      <body>
        <noscript>no js</noscript>
        <h1> Title </h1>
        <p> Some   text\n with   spacing </p>
      </body>
    </html>
    """
    out = clean_html_to_text(html)
    # Noise removed, whitespace collapsed, readable words present
    assert "console.log" not in out
    assert "body {color" not in out
    assert "no js" not in out
    # Contains title/text and no double spaces
    assert "Title" in out
    assert "Some text with spacing" in out

