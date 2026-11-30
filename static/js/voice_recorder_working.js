// Voice recorder using Web Speech API (browser-native, supports Hindi + English)
// Falls back to file upload if Web Speech API is unavailable
class WorkingVoiceRecorder {
    constructor() {
        this.isRecording = false;
        this.recognition = null;
        this.finalTranscript = '';
        this.selectedLang = 'en-IN';
        this.init();
    }

    init() {
        this.createUI();
        this.setupEventListeners();
    }

    createUI() {
        const textarea = document.querySelector('textarea[name="description"]');
        if (!textarea) return;

        const container = document.createElement('div');
        container.className = 'working-voice-recorder';
        container.innerHTML = `
            <div style="margin:15px 0;padding:15px;border:2px dashed #007bff;border-radius:8px;background:#f8f9fa;">
                <h4 style="margin:0 0 8px 0;color:#007bff;">🎤 Voice Input</h4>
                <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:8px;">
                    <select id="voice-lang-select" style="padding:6px 10px;border:1px solid #ccc;border-radius:5px;">
                        <option value="en-IN">English (India)</option>
                        <option value="hi-IN">हिंदी (Hindi)</option>
                        <option value="mr-IN">मराठी (Marathi)</option>
                        <option value="gu-IN">ગુજરાતી (Gujarati)</option>
                        <option value="ta-IN">தமிழ் (Tamil)</option>
                        <option value="te-IN">తెలుగు (Telugu)</option>
                    </select>
                    <button type="button" id="record-voice-btn" class="btn btn-primary">🎤 Start Recording</button>
                    <input type="file" id="voice-file-input" accept="audio/*" style="display:none;">
                    <button type="button" id="upload-voice-btn" class="btn btn-secondary">📁 Upload Audio</button>
                </div>
                <div id="voice-status" style="margin-top:8px;font-size:0.9em;min-height:20px;"></div>
                <div id="voice-result" style="margin-top:8px;padding:10px;background:white;border-radius:5px;display:none;"></div>
            </div>
        `;
        textarea.parentNode.insertBefore(container, textarea.nextSibling);

        this.recordBtn = document.getElementById('record-voice-btn');
        this.uploadBtn = document.getElementById('upload-voice-btn');
        this.fileInput = document.getElementById('voice-file-input');
        this.statusDiv = document.getElementById('voice-status');
        this.resultDiv = document.getElementById('voice-result');
        this.langSelect = document.getElementById('voice-lang-select');

        // Sync language select with page language dropdown
        const pageLangSelect = document.querySelector('select[name="language"]');
        if (pageLangSelect) {
            pageLangSelect.addEventListener('change', () => {
                this.langSelect.value = pageLangSelect.value === 'hindi' ? 'hi-IN' : 'en-IN';
                this.selectedLang = this.langSelect.value;
            });
        }
    }

    setupEventListeners() {
        this.langSelect.addEventListener('change', () => {
            this.selectedLang = this.langSelect.value;
        });

        this.recordBtn.addEventListener('click', () => {
            if (this.isRecording) {
                this.stopRecording();
            } else {
                this.startRecording();
            }
        });

        this.uploadBtn.addEventListener('click', () => this.fileInput.click());
        this.fileInput.addEventListener('change', (e) => {
            if (e.target.files[0]) this.processAudioFile(e.target.files[0]);
        });
    }

    async startRecording() {
        // Primary: MediaRecorder -> sends real audio to Whisper AI backend (/api/voice_process_async)
        if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia && typeof MediaRecorder !== 'undefined') {
            try {
                this.mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
                const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
                    ? 'audio/webm;codecs=opus'
                    : (MediaRecorder.isTypeSupported('audio/webm') ? 'audio/webm' : '');
                this.mediaRecorder = mimeType
                    ? new MediaRecorder(this.mediaStream, { mimeType })
                    : new MediaRecorder(this.mediaStream);
                this.audioChunks = [];
                this.recordingMode = 'whisper';

                this.mediaRecorder.ondataavailable = (e) => {
                    if (e.data && e.data.size > 0) this.audioChunks.push(e.data);
                };

                this.mediaRecorder.onstop = async () => {
                    this.mediaStream.getTracks().forEach(t => t.stop());
                    const blob = new Blob(this.audioChunks, { type: this.mediaRecorder.mimeType || 'audio/webm' });
                    if (blob.size > 0) {
                        const ext = (this.mediaRecorder.mimeType || '').includes('ogg') ? 'ogg' : 'webm';
                        const file = new File([blob], `recording.${ext}`, { type: blob.type });
                        await this.processAudioFile(file);
                    } else {
                        this.statusDiv.innerHTML = '<span style="color:#dc3545;">⚠️ No audio captured. Please try again.</span>';
                    }
                };

                this.mediaRecorder.start();
                this.isRecording = true;
                this.recordBtn.textContent = '⏹️ Stop Recording';
                this.recordBtn.className = 'btn btn-danger';
                this.statusDiv.innerHTML = '<span style="color:#dc3545;">🔴 Recording for Whisper AI... Speak clearly</span>';
                return;
            } catch (err) {
                if (err && (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError')) {
                    this.statusDiv.innerHTML = '<span style="color:#dc3545;">❌ Microphone access denied. Allow microphone in browser settings.</span>';
                    return;
                }
                // Otherwise fall through to Web Speech API fallback
            }
        }

        // Fallback: Web Speech API
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

        if (!SpeechRecognition) {
            this.statusDiv.innerHTML = '<span style="color:#dc3545;">❌ Browser does not support voice recording. Upload an audio file instead.</span>';
            return;
        }

        this.recordingMode = 'webspeech';
        this.recognition = new SpeechRecognition();
        this.recognition.lang = this.selectedLang;
        this.recognition.continuous = true;
        this.recognition.interimResults = true;
        this.recognition.maxAlternatives = 1;
        this.finalTranscript = '';

        this.recognition.onstart = () => {
            this.isRecording = true;
            this.recordBtn.textContent = '⏹️ Stop Recording';
            this.recordBtn.className = 'btn btn-danger';
            this.statusDiv.innerHTML = '<span style="color:#dc3545;">🔴 Recording... Speak clearly</span>';
        };

        this.recognition.onresult = (event) => {
            let interim = '';
            for (let i = event.resultIndex; i < event.results.length; i++) {
                const transcript = event.results[i][0].transcript;
                if (event.results[i].isFinal) {
                    this.finalTranscript += transcript + ' ';
                } else {
                    interim += transcript;
                }
            }
            this.statusDiv.innerHTML = `<span style="color:#dc3545;">🔴 Recording...</span> <em style="color:#555;">${this.finalTranscript}${interim}</em>`;
        };

        this.recognition.onerror = (event) => {
            this.isRecording = false;
            this.recordBtn.textContent = '🎤 Start Recording';
            this.recordBtn.className = 'btn btn-primary';
            const msgs = {
                'not-allowed': '❌ Microphone access denied. Allow microphone in browser settings.',
                'no-speech': '⚠️ No speech detected. Please speak clearly.',
                'network': '❌ Network error. Check internet connection.',
                'audio-capture': '❌ No microphone found.'
            };
            this.statusDiv.innerHTML = `<span style="color:#dc3545;">${msgs[event.error] || '❌ Error: ' + event.error}</span>`;
        };

        this.recognition.onend = () => {
            if (this.isRecording) {
                this.isRecording = false;
                this.recordBtn.textContent = '🎤 Start Recording';
                this.recordBtn.className = 'btn btn-primary';
            }
            if (this.finalTranscript.trim()) {
                this.sendTextToBackend(this.finalTranscript.trim());
            }
        };

        this.recognition.start();
    }

    stopRecording() {
        if (this.recordingMode === 'whisper' && this.mediaRecorder && this.mediaRecorder.state !== 'inactive') {
            this.mediaRecorder.stop();
        } else if (this.recognition) {
            this.recognition.stop();
        }
        this.isRecording = false;
        this.recordBtn.textContent = '🎤 Start Recording';
        this.recordBtn.className = 'btn btn-primary';
        this.statusDiv.innerHTML = '<span style="color:#ffc107;">⏳ Transcribing with Whisper AI...</span>';
    }

    // Send already-transcribed text to backend for NLP analysis
    async sendTextToBackend(text) {
        try {
            // Create a tiny text blob and send as audio — backend will use smart fallback
            // Better: call a dedicated text-analysis endpoint
            const resp = await fetch('/api/analyze_voice_text', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({text: text, language: this.selectedLang})
            });

            if (resp.ok) {
                const result = await resp.json();
                if (result.success) {
                    this.displayResult({
                        ...result,
                        original_text: text,
                        text: result.complaint_summary || text,
                        language: this.selectedLang.split('-')[0],
                        confidence: 0.95,
                        processing_time: 0.1
                    });
                    this.updateTextarea(result.complaint_summary || text);
                    return;
                }
            }
        } catch (e) {
            // fallback: just use the text directly
        }
        // Direct fallback — use transcript as-is
        this.displayResult({
            original_text: text,
            text: text,
            language: this.selectedLang.split('-')[0],
            confidence: 0.95,
            processing_time: 0.1,
            issue_type: 'unknown'
        });
        this.updateTextarea(text);
    }

    // For uploaded audio files — send to backend
    async processAudioFile(file) {
        this.statusDiv.innerHTML = '<span style="color:#ffc107;">⏳ Transcribing with Whisper AI...</span>';
        try {
            const formData = new FormData();
            formData.append('audio', file, file.name || 'voice.webm');
            if (this.selectedLang) {
                formData.append('language', this.selectedLang);
            }

            const response = await fetch('/api/voice_process_async', {method: 'POST', body: formData});
            if (!response.ok) throw new Error(`HTTP ${response.status}`);

            const result = await response.json();
            if (result.success && result.text) {
                this.displayResult(result);
                this.updateTextarea(result.original_text || result.text);
            } else {
                this.statusDiv.innerHTML = '<span style="color:#dc3545;">❌ Could not recognize speech in file. Ensure audio is clear.</span>';
            }
        } catch (error) {
            this.statusDiv.innerHTML = '<span style="color:#dc3545;">❌ Upload failed. Check connection and try again.</span>';
        }
    }

    displayResult(result) {
        const confidence = Math.round((result.confidence || 0.9) * 100);
        let extra = '';
        if (result.issue_type && result.issue_type !== 'unknown') {
            extra += `<br><strong>Issue:</strong> ${result.issue_type.charAt(0).toUpperCase() + result.issue_type.slice(1)}`;
        }
        if (result.location) extra += `<br><strong>Location:</strong> ${result.location}`;
        if (result.urgency) extra += `<br><strong>Priority:</strong> ${result.urgency}`;

        this.resultDiv.innerHTML = `
            <div style="border-left:4px solid #28a745;padding-left:10px;">
                <strong>✅ Voice Recognized (${result.language || 'unknown'})</strong><br>
                <em>"${result.original_text || result.text}"</em>${extra}<br>
                <small style="color:#6c757d;">Confidence: ${confidence}%</small>
            </div>`;
        this.resultDiv.style.display = 'block';
        this.statusDiv.innerHTML = '<span style="color:#28a745;">✅ Voice analyzed and form updated!</span>';
        this.autoFillForm(result);
    }

    updateTextarea(text) {
        const textarea = document.querySelector('textarea[name="description"]');
        if (textarea && text) {
            textarea.value = text.trim();
            textarea.dispatchEvent(new Event('input', {bubbles: true}));
        }
    }

    autoFillForm(result) {
        if (result.issue_type && result.issue_type !== 'unknown') {
            const sel = document.querySelector('select[name="issue_type"]');
            if (sel) {
                const opt = Array.from(sel.options).find(o => o.value.toLowerCase() === result.issue_type.toLowerCase());
                if (opt) { sel.value = opt.value; sel.dispatchEvent(new Event('change', {bubbles: true})); }
            }
        }
    }
}

document.addEventListener('DOMContentLoaded', function() {
    if (document.querySelector('textarea[name="description"]')) {
        new WorkingVoiceRecorder();
    }
});
