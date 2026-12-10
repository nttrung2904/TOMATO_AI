'use strict';

function escapeHtml(value) {
  const entities = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  return String(value ?? '').replace(/[&<>"']/g, character => entities[character]);
}

function localLink(value) {
  if (typeof value !== 'string' || !value.startsWith('/') || value.startsWith('//') || value.includes('\\')) {
    return null;
  }
  const url = new URL(value, window.location.origin);
  return url.origin === window.location.origin ? url.href : null;
}

function renderMarkdown(container, text) {
  if (typeof marked === 'undefined') {
    container.textContent = text;
    return;
  }

  const tags = new Set('a b blockquote br code del div em h1 h2 h3 h4 h5 h6 hr i li ol p pre s strong table tbody td th thead tr ul'.split(' '));
  const blocked = new Set(['script', 'style', 'iframe', 'object', 'template', 'svg', 'math']);
  function copyChildren(source, target) {
    for (const child of source.childNodes) {
      if (child.nodeType === Node.TEXT_NODE) {
        target.append(document.createTextNode(child.textContent));
        continue;
      }
      if (child.nodeType !== Node.ELEMENT_NODE || blocked.has(child.localName)) continue;
      if (!tags.has(child.localName)) {
        copyChildren(child, target);
        continue;
      }
      const element = document.createElement(child.localName);
      if (child.localName === 'a' && child.hasAttribute('href')) {
        try {
          const url = new URL(child.getAttribute('href'), window.location.href);
          if (['https:', 'http:', 'mailto:'].includes(url.protocol)) element.href = url.href;
        } catch {
          // Keep the link label visible without a destination.
        }
      }
      copyChildren(child, element);
      target.append(element);
    }
  }

  try {
    const source = document.createElement('template');
    source.innerHTML = marked.parse(String(text ?? ''), { async: false });
    const result = document.createDocumentFragment();
    copyChildren(source.content, result);
    container.replaceChildren(result);
  } catch {
    container.textContent = text;
  }
}
