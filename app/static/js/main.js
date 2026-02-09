// =============================================================================
// THAI-ENGLISH TRANSLATION APP JAVASCRIPT
// =============================================================================

async function doTranslate() {
    const inputText = document.getElementById('thai-input').value.trim();
    
    if (!inputText) {
        alert('กรุณาใส่ข้อความภาษาไทย');
        return;
    }
    
    const translateBtn = document.getElementById('translate-btn');
    const resultBox = document.getElementById('translation-result');
    const tokensSection = document.getElementById('tokens-section');
    const attentionSection = document.getElementById('attention-section');
    
    // Show loading
    translateBtn.disabled = true;
    translateBtn.textContent = 'Translating...';
    resultBox.innerHTML = '<p style="color: #999;">Translating...</p>';
    
    try {
        const response = await fetch('/translate', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ text: inputText })
        });
        
        const data = await response.json();
        
        if (data.success) {
            // Show translation
            resultBox.innerHTML = `<p class="translation-text">${data.translation}</p>`;
            
            // Show tokens
            displayTokens(data.source_tokens, data.target_tokens);
            if (tokensSection) tokensSection.style.display = 'block';
            
            // Show attention map
            if (data.attention_image && attentionSection) {
                const img = document.getElementById('attention-image');
                if (img) {
                    img.src = 'data:image/png;base64,' + data.attention_image;
                }
                attentionSection.style.display = 'block';
            }
        } else {
            resultBox.innerHTML = `<p style="color: red;">Error: ${data.error}</p>`;
        }
        
    } catch (error) {
        console.error('Error:', error);
        resultBox.innerHTML = `<p style="color: red;">Error: ${error.message}</p>`;
    } finally {
        translateBtn.disabled = false;
        translateBtn.textContent = 'Translate';
    }
}

function displayTokens(sourceTokens, targetTokens) {
    const sourceContainer = document.getElementById('source-tokens');
    const targetContainer = document.getElementById('target-tokens');
    
    if (sourceContainer) {
        sourceContainer.innerHTML = '';
        sourceTokens.forEach(token => {
            const span = document.createElement('span');
            span.className = 'token';
            span.textContent = token;
            sourceContainer.appendChild(span);
        });
    }
    
    if (targetContainer) {
        targetContainer.innerHTML = '';
        targetTokens.forEach(token => {
            const span = document.createElement('span');
            span.className = 'token';
            span.textContent = token;
            targetContainer.appendChild(span);
        });
    }
}

function setExample(text) {
    document.getElementById('thai-input').value = text;
    doTranslate();
}

// Allow Ctrl+Enter to translate
document.addEventListener('DOMContentLoaded', function() {
    const textarea = document.getElementById('thai-input');
    if (textarea) {
        textarea.addEventListener('keydown', function(e) {
            if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                e.preventDefault();
                doTranslate();
            }
        });
    }
});