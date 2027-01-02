
// ==========================================
// DOM ELEMENTS & STATE
// ==========================================

const chatForm = document.getElementById("chat-form");
const messageInput = document.getElementById("message-input");
const conversation = document.getElementById("conversation");
const sendButton = document.getElementById("send-button");
const connectionStatus = document.getElementById("connection-status");

const micButton = document.getElementById("mic-button");
const micStatus = document.getElementById("mic-status");
const transcript = document.getElementById("transcript");

let sessionId = crypto.randomUUID();
let recognition = null;
let isListening = false;
let isSubmittingVoice = false;
let isChatRequestInProgress = false;

let finalTranscript = "";
let recognitionError = null;

let sttStartTime = null;
let ttsStartTime = null;


// ==========================================
// CHAT UI
// ==========================================

function addMessage(text, sender) {
    const message = document.createElement("div");
    message.className = `message ${sender}-message`;

    const label = document.createElement("div");
    label.className = "message-label";
    label.textContent = sender === "user" ? "You" : "AI Receptionist";

    const paragraph = document.createElement("p");
    paragraph.textContent = text;

    message.appendChild(label);
    message.appendChild(paragraph);

    conversation.appendChild(message);
    conversation.scrollTop = conversation.scrollHeight;
}


// ==========================================
// TEXT-TO-SPEECH (TTS)
// ==========================================

function speakResponse(text) {
    if (!("speechSynthesis" in window)) {
        console.warn("Speech synthesis is not supported.");
        return;
    }

    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(text);

    utterance.lang = "en-IN";
    utterance.rate = 1.0;
    utterance.pitch = 1.0;
    utterance.volume = 1.0;

    utterance.onstart = () => {
        ttsStartTime = performance.now();

        console.info("TTS_STARTED", {
            session_id: sessionId,
            timestamp: new Date().toISOString()
        });

        connectionStatus.textContent = "Speaking...";
    };

    utterance.onend = () => {
        const duration = ttsStartTime !== null
            ? performance.now() - ttsStartTime
            : null;

        console.info("TTS_COMPLETED", {
            session_id: sessionId,
            duration_ms: duration !== null
                ? Number(duration.toFixed(2))
                : null,
            timestamp: new Date().toISOString()
        });

        ttsStartTime = null;
        connectionStatus.textContent = "Ready";
    };

    utterance.onerror = (event) => {
        console.error("TTS_ERROR", {
            session_id: sessionId,
            error: event.error,
            timestamp: new Date().toISOString()
        });

        ttsStartTime = null;
        connectionStatus.textContent = "Ready";
    };

    window.speechSynthesis.speak(utterance);
}


// ==========================================
// CHAT API SUBMISSION
// ==========================================

chatForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    const message = messageInput.value.trim();

    if (!message || isChatRequestInProgress) return;

    isChatRequestInProgress = true;
    const apiStartTime = performance.now();

    addMessage(message, "user");
    messageInput.value = "";

    sendButton.disabled = true;
    micButton.disabled = true;
    connectionStatus.textContent = "Thinking...";

    try {
        const response = await fetch("/api/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                session_id: sessionId,
                message: message,
            }),
        });

        if (!response.ok) {
            throw new Error(`Server returned ${response.status}`);
        }

        const data = await response.json();

        const apiDuration = performance.now() - apiStartTime;

        console.info("API_REQUEST_COMPLETED", {
            session_id: sessionId,
            duration_ms: Number(apiDuration.toFixed(2)),
            status: data.status,
            timestamp: new Date().toISOString()
        });

        addMessage(data.answer, "assistant");

        if (data.status === "emergency") {
            connectionStatus.textContent = "Emergency response";
        }

        speakResponse(data.answer);

    } catch (error) {
        console.error("Chat error:", error);

        const errorMessage =
            "I'm sorry, but I'm unable to process your request right now. Please try again.";

        addMessage(errorMessage, "assistant");
        speakResponse(errorMessage);

        connectionStatus.textContent = "Connection error";

    } finally {
        isChatRequestInProgress = false;
        isSubmittingVoice = false;

        sendButton.disabled = false;
        micButton.disabled = !recognition;

        messageInput.focus();
    }
});


// ==========================================
// SPEECH-TO-TEXT (STT)
// ==========================================

const SpeechRecognition =
    window.SpeechRecognition || window.webkitSpeechRecognition;

if (SpeechRecognition) {
    recognition = new SpeechRecognition();

    recognition.lang = "en-IN";
    recognition.continuous = false;
    recognition.interimResults = true;

    // --------------------------------------
    // Recognition started
    // --------------------------------------

    recognition.onstart = () => {
        isListening = true;

        sttStartTime = performance.now();

        console.info("STT_STARTED", {
            session_id: sessionId,
            timestamp: new Date().toISOString()
        });

        finalTranscript = "";
        recognitionError = null;

        micButton.textContent = "⏹ Stop listening";
        micStatus.textContent = "Listening...";
        transcript.textContent = "Listening for your speech...";
    };


    // --------------------------------------
    // Recognition results
    // --------------------------------------

    recognition.onresult = (event) => {
        let interimTranscript = "";

        // Rebuild the complete transcript from the current
        // recognition session to avoid losing earlier results.

        const currentFinalTranscript = [];

        for (let i = 0; i < event.results.length; i++) {
            const recognisedText =
                event.results[i][0].transcript.trim();

            if (event.results[i].isFinal) {
                if (recognisedText) {
                    currentFinalTranscript.push(recognisedText);
                }
            } else {
                interimTranscript += recognisedText + " ";
            }
        }

        finalTranscript = currentFinalTranscript.join(" ").trim();

        // Display final and interim speech progressively.
        const displayedTranscript = [
            finalTranscript,
            interimTranscript.trim()
        ].filter(Boolean).join(" ");

        if (displayedTranscript) {
            transcript.textContent =
                `Recognising: ${displayedTranscript}`;
        }
    };


    // --------------------------------------
    // Recognition errors
    // --------------------------------------

    recognition.onerror = (event) => {
        console.warn("Speech recognition error:", event.error);

        recognitionError = event.error;

        if (event.error === "no-speech") {
            micStatus.textContent =
                "No speech detected. Please try again.";

        } else if (event.error === "not-allowed") {
            micStatus.textContent =
                "Microphone permission denied.";

        } else if (event.error === "audio-capture") {
            micStatus.textContent =
                "No microphone detected.";

        } else if (event.error === "network") {
            micStatus.textContent =
                "Speech recognition network error. Please try again.";

        } else if (event.error !== "aborted") {
            micStatus.textContent =
                `Recognition error: ${event.error}`;
        }
    };


    // --------------------------------------
    // Recognition ended
    // --------------------------------------

    recognition.onend = () => {
        isListening = false;

        const sttDuration = sttStartTime !== null
            ? performance.now() - sttStartTime
            : null;

        console.info("STT_COMPLETED", {
            session_id: sessionId,
            duration_ms: sttDuration !== null
                ? Number(sttDuration.toFixed(2))
                : null,
            timestamp: new Date().toISOString(),
            success: Boolean(finalTranscript.trim()),
            error: recognitionError
        });

        sttStartTime = null;

        micButton.textContent = "🎤 Start speaking";

        // Do not submit if another chat request is running.
        if (isChatRequestInProgress) {
            return;
        }

        const recognisedText = finalTranscript.trim();

        if (recognisedText && !isSubmittingVoice) {

            isSubmittingVoice = true;

            messageInput.value = recognisedText;

            transcript.textContent =
                `Recognised: "${recognisedText}"`;

            micStatus.textContent =
                "Speech recognised. Sending...";

            // Submit only after the recognition session ends.
            chatForm.requestSubmit();

        } else if (recognitionError === "no-speech") {

            micStatus.textContent =
                "No speech detected. Please try again.";

            transcript.textContent =
                "I couldn't recognise your speech. Please try again.";

        } else if (recognitionError) {

            transcript.textContent =
                "Speech recognition was unsuccessful. Please try again.";

        } else {

            micStatus.textContent =
                "Microphone is off";

            transcript.textContent =
                "No complete speech was recognised. Please try again.";
        }

        finalTranscript = "";
        recognitionError = null;
    };


    // --------------------------------------
    // Microphone button
    // --------------------------------------

    micButton.addEventListener("click", () => {

        if (isChatRequestInProgress) return;

        if (isListening) {
            recognition.stop();
            return;
        }

        try {
            transcript.textContent =
                "Listening for your speech...";

            recognition.start();

        } catch (error) {
            console.warn(
                "Unable to start recognition:",
                error
            );

            micStatus.textContent =
                "Please wait a moment and try again.";
        }
    });

} else {

    micButton.disabled = true;

    micStatus.textContent =
        "Speech recognition is not supported by this browser.";

    transcript.textContent =
        "You can use the text box below to communicate.";
}


// ==========================================
// INITIAL SPOKEN GREETING
// ==========================================

// Attempt to speak the initial greeting when the page loads.
// Some browsers may block automatic audio until user interaction.

window.addEventListener("load", () => {

    const greeting = conversation
        .querySelector(".assistant-message p");

    if (greeting) {
        setTimeout(() => {
            speakResponse(greeting.textContent.trim());
        }, 700);
    }
});
