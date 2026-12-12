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

const phoneCapture = document.getElementById("phone-capture");
const voicePhoneNumber = document.getElementById("voice-phone-number");
const usePhoneNumberButton = document.getElementById("use-phone-number");

let sessionId = crypto.randomUUID();

// ==========================================
// DEDICATED PHONE NUMBER CAPTURE
// ==========================================

voicePhoneNumber.addEventListener("input", () => {
    // Keep digits only and limit the value to 10 digits.
    voicePhoneNumber.value = voicePhoneNumber.value
        .replace(/\D/g, "")
        .slice(0, 10);
});

usePhoneNumberButton.addEventListener("click", () => {
    const phoneNumber = voicePhoneNumber.value.trim();

    if (!/^[6-9]\d{9}$/.test(phoneNumber)) {
        transcript.textContent =
            "Please enter a valid 10-digit Indian mobile number.";
        return;
    }

    // Send the number through the existing conversation.
    messageInput.value = phoneNumber;
    phoneCapture.hidden = true;
    voicePhoneNumber.value = "";

    chatForm.requestSubmit();
});

// ==========================================
// CHAT UI & MESSAGING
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

    // Stop any previous speech.
    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(text);

    utterance.lang = "en-IN";
    utterance.rate = 1.0;
    utterance.pitch = 1.0;
    utterance.volume = 1.0;

    utterance.onstart = () => {
        connectionStatus.textContent = "Speaking...";
    };

    utterance.onend = () => {
        connectionStatus.textContent = "Ready";
    };

    utterance.onerror = (event) => {
        console.error("TTS error:", event.error);
        connectionStatus.textContent = "Ready";
    };

    window.speechSynthesis.speak(utterance);
}

chatForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    const message = messageInput.value.trim();

    if (!message) return;

    addMessage(message, "user");
    messageInput.value = "";
    sendButton.disabled = true;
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

        addMessage(data.answer, "assistant");

        // Show dedicated phone capture when requested by the receptionist.
        
        // Show dedicated phone capture based on backend workflow state.

        if (data.expected_input === "phone") {
            phoneCapture.hidden = false;
            voicePhoneNumber.value = "";
            voicePhoneNumber.focus();
        } else {
            phoneCapture.hidden = true;
            voicePhoneNumber.value = "";
        }

        speakResponse(data.answer);

        connectionStatus.textContent =
            data.status === "emergency" ? "Emergency response" : "Ready";

    } catch (error) {
        console.error("Chat error:", error);

        addMessage(
            "I'm sorry, but I'm unable to process your request right now. Please try again.",
            "assistant"
        );

        connectionStatus.textContent = "Connection error";

    } finally {
        sendButton.disabled = false;
        messageInput.focus();
    }
});

// ==========================================
// SPEECH-TO-TEXT (STT)
// ==========================================


// ==========================================
// SPEECH-TO-TEXT (STT)
// ==========================================

const SpeechRecognition =
    window.SpeechRecognition || window.webkitSpeechRecognition;

let recognition = null;
let isListening = false;

if (SpeechRecognition) {
    recognition = new SpeechRecognition();

    recognition.lang = "en-IN";
    recognition.continuous = false;
    recognition.interimResults = true;

    recognition.onstart = () => {
        isListening = true;
        micButton.textContent = "⏹ Stop listening";
        micStatus.textContent = "Listening...";
        transcript.textContent = "Listening for your speech...";
    };

    
    recognition.onresult = (event) => {
        let finalTranscript = "";
        let interimTranscript = "";

        // Process every result in this recognition session.
        for (let i = 0; i < event.results.length; i++) {
            const recognisedText = event.results[i][0].transcript;

            if (event.results[i].isFinal) {
                finalTranscript += recognisedText + " ";
            } else {
                interimTranscript += recognisedText;
            }
        }

        const finalText = finalTranscript.trim();

        if (finalText) {
            if (!phoneCapture.hidden) {
                // Extract digits when the receptionist is collecting a phone number.
                voicePhoneNumber.value = finalText
                    .replace(/\D/g, "")
                    .slice(0, 10);
            } else {
                messageInput.value = finalText;
            }

            transcript.textContent =
                `Recognised: "${finalText}". Please review and edit before sending.`;

            micStatus.textContent = "Speech recognised. Review your message.";
        } else if (interimTranscript.trim()) {
            transcript.textContent = `Recognising: ${interimTranscript}`;
        }
    };

    recognition.onerror = (event) => {
        console.warn("Speech recognition:", event.error);

        if (event.error === "no-speech") {
            micStatus.textContent = "No speech detected. Please try again.";
        } else if (event.error === "not-allowed") {
            micStatus.textContent = "Microphone permission denied.";
        } else if (event.error === "audio-capture") {
            micStatus.textContent = "No microphone detected.";
        } else {
            micStatus.textContent = `Recognition error: ${event.error}`;
        }

        micButton.textContent = "🎤 Start speaking";
    };

    recognition.onend = () => {
        isListening = false;
        micButton.textContent = "🎤 Start speaking";

        if (micStatus.textContent === "Listening...") {
            micStatus.textContent = "Microphone is off";
        }
    };

    micButton.addEventListener("click", () => {
        if (isListening) {
            recognition.stop();
        } else {
            transcript.textContent = "Listening for your speech...";

            try {
                recognition.start();
            } catch (error) {
                console.warn("Unable to start recognition:", error);
                micStatus.textContent = "Please wait a moment and try again.";
            }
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
// APPOINTMENT REQUEST SUBMISSION
// ==========================================

const appointmentForm = document.getElementById("appointment-form");
const appointmentButton = document.getElementById("appointment-button");
const appointmentResult = document.getElementById("appointment-result");

appointmentForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    const patientName = document.getElementById("patient-name").value.trim();
    const phoneNumber = document.getElementById("phone-number").value.trim();
    const appointmentTime = document.getElementById("appointment-time").value;
    const reason = document.getElementById("appointment-reason").value.trim();

    if (!appointmentTime) {
        appointmentResult.textContent = "Please select an appointment date and time.";
        return;
    }

    // Convert the selected local date/time into an ISO UTC timestamp.
    const appointmentDate = new Date(appointmentTime);

    if (Number.isNaN(appointmentDate.getTime())) {
        appointmentResult.textContent = "Please enter a valid appointment date and time.";
        return;
    }

    const appointmentPayload = {
        patient_name: patientName,
        phone_number: phoneNumber,
        appointment_time: appointmentDate.toISOString(),
        reason: reason,
    };

    appointmentButton.disabled = true;
    appointmentResult.textContent = "Submitting your appointment request...";

    try {
        const response = await fetch("/api/appointments", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify(appointmentPayload),
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Unable to submit your appointment request."
            );
        }

        appointmentResult.textContent =
            `Request submitted successfully! Appointment ID: ${data.appointment_id}. ` +
            `Status: ${data.status}. ${data.message}`;

        appointmentResult.style.color = "#18794e";

        appointmentForm.reset();

    } catch (error) {
        console.error("Appointment submission error:", error);

        appointmentResult.textContent =
            error.message || "Unable to submit your request. Please try again.";

        appointmentResult.style.color = "#c0392b";

    } finally {
        appointmentButton.disabled = false;
    }
});
