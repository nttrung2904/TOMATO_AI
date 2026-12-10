"""Render wiki Markdown with a small HTML allowlist."""

from html import escape
from html.parser import HTMLParser
from urllib.parse import urlsplit

from markupsafe import Markup

try:
    import markdown
except ImportError:
    markdown = None


TAGS = {
    'a', 'b', 'blockquote', 'br', 'code', 'dd', 'del', 'div', 'dl', 'dt', 'em',
    'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'hr', 'i', 'img', 'li', 'ol', 'p',
    'pre', 's', 'strong', 'table', 'tbody', 'td', 'th', 'thead', 'tr', 'ul',
}
VOID_TAGS = {'br', 'hr', 'img'}


def _safe_url(value, *, image=False):
    value = (value or '').strip()
    if not value or value.startswith('//') or '\\' in value or any(ord(c) < 32 for c in value):
        return None
    try:
        url = urlsplit(value)
    except ValueError:
        return None
    if not url.scheme and not url.netloc:
        return value
    if url.scheme in {'https', 'http'} and url.netloc:
        return value
    if not image and url.scheme == 'mailto':
        return value
    return None


class _AllowedHtml(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.output = []
        self.open_tags = []
        self.hidden_tag = None

    def handle_starttag(self, tag, attrs):
        if self.hidden_tag:
            return
        if tag in {'script', 'style', 'iframe', 'object', 'template', 'svg', 'math'}:
            self.hidden_tag = tag
            return
        if tag not in TAGS:
            return

        attrs = dict(attrs)
        allowed = {}
        if tag == 'a':
            allowed['href'] = _safe_url(attrs.get('href'))
            allowed['title'] = attrs.get('title')
        if tag == 'img':
            allowed['src'] = _safe_url(attrs.get('src'), image=True)
            if not allowed['src']:
                return
            allowed['alt'] = attrs.get('alt', '')
            allowed['title'] = attrs.get('title')
        rendered_attrs = ''.join(
            f' {name}="{escape(value, quote=True)}"' for name, value in allowed.items() if value is not None
        )
        self.output.append(f'<{tag}{rendered_attrs}>')
        if tag not in VOID_TAGS:
            self.open_tags.append(tag)

    def handle_endtag(self, tag):
        if self.hidden_tag:
            if tag == self.hidden_tag:
                self.hidden_tag = None
            return
        if tag in self.open_tags:
            while self.open_tags:
                current = self.open_tags.pop()
                self.output.append(f'</{current}>')
                if current == tag:
                    break

    def handle_data(self, data):
        if not self.hidden_tag:
            self.output.append(escape(data))

    def result(self):
        return Markup(''.join(self.output) + ''.join(f'</{tag}>' for tag in reversed(self.open_tags)))


def render_markdown(value):
    text = str(value or '')
    if markdown is None:
        return Markup('<br>').join(Markup.escape(line) for line in text.splitlines())
    parser = _AllowedHtml()
    parser.feed(markdown.markdown(text))
    parser.close()
    return parser.result()
