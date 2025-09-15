// Configuration
let config = {
    apiUrl: 'http://localhost:8000',
    topK: 3,
    useGraphMode: true // Default to graph mode for better results
};

// ===== Formatting helpers =====
function escapeHTML(str) {
    if (str == null) return '';
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function autoLinkUrls(str) {
    if (!str) return '';
    const urlRegex = /(https?:\/\/[^\s)]+)(?=[\s)\]\'".,!?;]*|$)/gi;
    return str.replace(urlRegex, function (url) {
        const safeUrl = escapeHTML(url);
        return `<a href="${safeUrl}" target="_blank" rel="noopener noreferrer">${safeUrl}</a>`;
    });
}

function splitAnswerAndSources(answer) {
    if (!answer) return { bodyText: '', sources: [] };
    const idx = answer.toLowerCase().lastIndexOf('sources:');
    if (idx === -1) {
        return { bodyText: answer.trim(), sources: [] };
    }
    const bodyText = answer.slice(0, idx).trim();
    const sourcesText = answer.slice(idx + 'sources:'.length).trim();
    const sources = extractSources(sourcesText);
    return { bodyText, sources };
}

function extractSources(text) {
    if (!text) return [];
    const results = [];
    const pattern = /(\d+\.\s*)?([^\n\r]*?)(?:\s*[—\-–]\s*|\s+)(https?:\/\/[^\s)]+)(?=\s*(\d+\.|$))/g;
    let match;
    while ((match = pattern.exec(text)) !== null) {
        const titleRaw = (match[2] || '').trim();
        const url = (match[3] || '').trim();
        if (url) {
            results.push({
                title: titleRaw || extractDomain(url),
                url
            });
        }
    }
    // Fallback: if none matched, just collect all URLs
    if (results.length === 0) {
        const urlOnly = text.match(/https?:\/\/[^\s)]+/g) || [];
        urlOnly.forEach((u) => results.push({ title: extractDomain(u), url: u }));
    }
    return results;
}

function extractDomain(url) {
    try {
        const u = new URL(url);
        return u.hostname.replace(/^www\./, '');
    } catch {
        return url;
    }
}

function formatAnswerHtml(text) {
    const safe = escapeHTML(text);
    const linked = autoLinkUrls(safe);
    return linked.replace(/\n/g, '<br>');
}

function renderSourcesList(sources) {
    if (!sources || sources.length === 0) return '';
    const items = sources.map((s, i) => {
        const safeTitle = escapeHTML(s.title || `Source ${i + 1}`);
        const safeUrl = escapeHTML(s.url);
        const domain = escapeHTML(extractDomain(s.url));
        return `
            <li class="break-words">
                <a class="text-indigo-600 hover:underline" href="${safeUrl}" target="_blank" rel="noopener noreferrer">${safeTitle}</a>
                <span class="ml-2 text-xs text-gray-500">(${domain})</span>
            </li>
        `;
    }).join('');

    return `
        <div class="mt-3 rounded-lg border border-gray-200 bg-gray-50 p-3">
            <div class="text-sm font-medium text-gray-700 mb-2">Sources</div>
            <ol class="list-decimal pl-5 space-y-1">${items}</ol>
        </div>
    `;
}

// Load settings from localStorage
function loadSettings() {
    const saved = localStorage.getItem('chatbotSettings');
    if (saved) {
        config = { ...config, ...JSON.parse(saved) };
        document.getElementById('apiUrl').value = config.apiUrl;
        document.getElementById('topK').value = config.topK;
        updateModeUI();
    }
}

// Save settings
function saveSettings() {
    config.apiUrl = document.getElementById('apiUrl').value;
    config.topK = parseInt(document.getElementById('topK').value);
    localStorage.setItem('chatbotSettings', JSON.stringify(config));
    closeSettings();
}

// Toggle mode between Direct RAG and Graph
function toggleMode() {
    config.useGraphMode = !config.useGraphMode;
    updateModeUI();
}

// Update mode UI
function updateModeUI() {
    const toggle = document.getElementById('modeToggle');
    const label = document.getElementById('modeLabel');
    const description = document.getElementById('modeDescription');

    if (config.useGraphMode) {
        toggle.classList.add('active');
        label.textContent = 'Agentic Graph';
        description.textContent = 'Smart routing with document search + web intelligence';
    } else {
        toggle.classList.remove('active');
        label.textContent = 'Direct RAG';
        description.textContent = 'Fast retrieval from documents only';
    }
}

// Settings modal functions
function openSettings() {
    document.getElementById('settingsModal').style.display = 'flex';
}

function closeSettings() {
    document.getElementById('settingsModal').style.display = 'none';
}

// Initialize
document.addEventListener('DOMContentLoaded', function () {
    loadSettings();
    updateModeUI();
    document.getElementById('welcomeTime').textContent = new Date().toLocaleTimeString();
    checkApiHealth();

    // Auto-resize textarea
    const textarea = document.getElementById('chatInput');
    textarea.addEventListener('input', function () {
        this.style.height = 'auto';
        this.style.height = Math.min(this.scrollHeight, 120) + 'px';
    });

    // Enter key to send
    textarea.addEventListener('keypress', function (e) {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });
});

// Check API health
async function checkApiHealth() {
    try {
        const response = await fetch(`${config.apiUrl}/health`);
        const data = await response.json();

        const statusIndicator = document.getElementById('statusIndicator');
        if (data.status === 'healthy') {
            statusIndicator.classList.add('connected');
            statusIndicator.title = data.message || 'API is healthy';
        } else {
            statusIndicator.classList.remove('connected');
            statusIndicator.title = data.message || 'API is not healthy';
        }

        // Also check API info for graph status
        const infoResponse = await fetch(`${config.apiUrl}/info`);
        const infoData = await infoResponse.json();
        console.log('API Info:', infoData);

        if (infoData.graph_status === 'initialized') {
            console.log('✅ Graph is initialized and ready');
        } else {
            console.warn('⚠️ Graph status:', infoData.graph_status);
        }

    } catch (error) {
        console.error('API health check failed:', error);
        const statusIndicator = document.getElementById('statusIndicator');
        statusIndicator.classList.remove('connected');
        statusIndicator.title = 'API connection failed';
    }
}

// Send message function
async function sendMessage() {
    const input = document.getElementById('chatInput');
    const message = input.value.trim();

    if (!message) return;

    // Add user message
    addMessage(message, 'user');
    input.value = '';
    input.style.height = 'auto';

    // Add loading message
    const loadingId = addLoadingMessage();

    try {
        // Choose endpoint based on mode
        const endpoint = config.useGraphMode ? '/graph/query' : '/query';

        const response = await fetch(`${config.apiUrl}${endpoint}`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                query: message,
                top_k: config.topK
            })
        });

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const data = await response.json();

        // Remove loading message
        removeLoadingMessage(loadingId);

        // Add bot response with graph metadata if available
        if (config.useGraphMode) {
            addGraphBotMessage(data);
        } else {
            addBotMessage(data.answer, data.retrieved_images, data.processing_time);
        }

    } catch (error) {
        console.error('Error:', error);
        removeLoadingMessage(loadingId);
        addErrorMessage('Sorry, I encountered an error. Please check if the API server is running.');
    }
}

// Add message to chat
function addMessage(content, sender) {
    const chatMessages = document.getElementById('chatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${sender}`;

    const time = new Date().toLocaleTimeString();
    const safe = formatAnswerHtml(String(content || ''));

    messageDiv.innerHTML = `
        <div class="message-content">
            <div class="answer text-[15px] leading-relaxed">${safe}</div>
            <div class="message-time">${time}</div>
        </div>
    `;

    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

// Add graph bot message with metadata
function addGraphBotMessage(data) {
    const chatMessages = document.getElementById('chatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message bot';

    const time = new Date().toLocaleTimeString();
    const answer = data.answer;
    const retrievedImages = data.retrieved_images || [];
    const processingTime = data.processing_time;
    const webSearchUsed = data.web_search_used;
    const contextSufficient = data.context_sufficient;

    const split = splitAnswerAndSources(answer || '');
    const formattedBody = formatAnswerHtml(split.bodyText);
    const sourcesHtml = renderSourcesList(split.sources);

    // Build images HTML
    let imagesHtml = '';
    if (retrievedImages && retrievedImages.length > 0) {
        imagesHtml = `
            <div class="retrieved-images">
                <h4>📷 Retrieved Images (${retrievedImages.length})</h4>
                <div class="image-grid">
                    ${retrievedImages.map((img, index) => {
            const imageSrc = img.image_base64 ? `data:image/png;base64,${img.image_base64}` : '';
            return `
                            <div class="image-item">
                                ${imageSrc ? `<img src="${imageSrc}" alt="Page ${img.page_number}" onclick="openImageModal('${imageSrc}', 'Page ${img.page_number}', ${(img.score * 100).toFixed(1)})" />` : ''}
                                <div class="image-info">
                                    <strong>Page ${img.page_number}</strong><br>
                                    Score: ${(img.score * 100).toFixed(1)}%
                                </div>
                            </div>
                        `;
        }).join('')}
                </div>
            </div>
        `;
    }

    // Build graph metadata HTML
    const metadataHtml = `
        <div class="graph-metadata">
            <div class="metadata-item">
                <span class="metadata-label">🔍 Document Context:</span>
                <span class="metadata-value ${contextSufficient ? 'success' : 'warning'}">
                    ${contextSufficient ? '✅ Sufficient' : '⚠️ Insufficient'}
                </span>
            </div>
            <div class="metadata-item">
                <span class="metadata-label">🌐 Web Search:</span>
                <span class="metadata-value ${webSearchUsed ? 'info' : ''}">
                    ${webSearchUsed ? '🔍 Used' : '➖ Not used'}
                </span>
            </div>
            <div class="metadata-item">
                <span class="metadata-label">🤖 Mode:</span>
                <span class="metadata-value info">Agentic Graph</span>
            </div>
        </div>
    `;

    const timeExtra = (typeof processingTime === 'number' && !isNaN(processingTime)) ? ` (${processingTime.toFixed(2)}s)` : '';

    messageDiv.innerHTML = `
        <div class="message-content">
            <div class="answer text-[15px] leading-relaxed">${formattedBody}</div>
            ${sourcesHtml}
            ${imagesHtml}
            ${metadataHtml}
            <div class="message-time">${time}${timeExtra}</div>
        </div>
    `;

    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

// Add bot message with retrieved images
function addBotMessage(answer, retrievedImages, processingTime) {
    const chatMessages = document.getElementById('chatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message bot';

    const time = new Date().toLocaleTimeString();

    const split = splitAnswerAndSources(answer || '');
    const formattedBody = formatAnswerHtml(split.bodyText);
    const sourcesHtml = renderSourcesList(split.sources);

    let imagesHtml = '';
    if (retrievedImages && retrievedImages.length > 0) {
        imagesHtml = `
            <div class="retrieved-images">
                <h4>📷 Retrieved Images (${retrievedImages.length})</h4>
                <div class="image-grid">
                    ${retrievedImages.map((img, index) => {
            const imageSrc = img.image_base64 ? `data:image/png;base64,${img.image_base64}` : '';
            return `
                            <div class="image-item">
                                ${imageSrc ? `<img src="${imageSrc}" alt="Page ${img.page_number}" onclick="openImageModal('${imageSrc}', 'Page ${img.page_number}', ${(img.score * 100).toFixed(1)})" />` : ''}
                                <div class="image-info">
                                    <strong>Page ${img.page_number}</strong><br>
                                    Score: ${(img.score * 100).toFixed(1)}%
                                </div>
                            </div>
                        `;
        }).join('')}
                </div>
            </div>
        `;
    }

    const timeExtra = (typeof processingTime === 'number' && !isNaN(processingTime)) ? ` (${processingTime.toFixed(2)}s)` : '';

    messageDiv.innerHTML = `
        <div class="message-content">
            <div class="answer text-[15px] leading-relaxed">${formattedBody}</div>
            ${sourcesHtml}
            ${imagesHtml}
            <div class="message-time">${time}${timeExtra}</div>
        </div>
    `;

    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

// Add loading message
function addLoadingMessage() {
    const chatMessages = document.getElementById('chatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message bot';
    const loadingId = 'loading-' + Date.now();
    messageDiv.id = loadingId;

    const loadingText = config.useGraphMode ?
        'Analyzing documents and searching web if needed' :
        'Searching documents';

    messageDiv.innerHTML = `
        <div class="message-content">
            <div class="loading">
                <span>${loadingText}</span>
                <div class="loading-dots">
                    <span></span>
                    <span></span>
                    <span></span>
                </div>
            </div>
        </div>
    `;

    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return loadingId;
}

// Remove loading message
function removeLoadingMessage(loadingId) {
    const loadingElement = document.getElementById(loadingId);
    if (loadingElement) {
        loadingElement.remove();
    }
}

// Add error message
function addErrorMessage(message) {
    const chatMessages = document.getElementById('chatMessages');
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message bot';

    const time = new Date().toLocaleTimeString();

    messageDiv.innerHTML = `
        <div class="message-content">
            <div class="error-message">${message}</div>
            <div class="message-time">${time}</div>
        </div>
    `;

    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

// Image modal functions
function openImageModal(imageSrc, pageNumber, score) {
    const modal = document.getElementById('imageModal');
    const modalImage = document.getElementById('modalImage');
    const modalInfo = document.getElementById('modalImageInfo');

    modalImage.src = imageSrc;
    modalInfo.innerHTML = `${pageNumber} • Score: ${score}%`;
    modal.style.display = 'flex';
}

function closeImageModal() {
    const modal = document.getElementById('imageModal');
    modal.style.display = 'none';
}

// Close modals when clicking outside
window.onclick = function (event) {
    const settingsModal = document.getElementById('settingsModal');
    const imageModal = document.getElementById('imageModal');

    if (event.target === settingsModal) {
        closeSettings();
    }
    if (event.target === imageModal) {
        closeImageModal();
    }
}

// Close image modal with Escape key
document.addEventListener('keydown', function (event) {
    if (event.key === 'Escape') {
        closeImageModal();
        closeSettings();
    }
});


