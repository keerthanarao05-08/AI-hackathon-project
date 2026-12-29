# Hackathon presentation guide

## Five-minute walkthrough

1. Open Home and introduce the three specialties and the research-only disclaimer.
2. Open Medical Image Lab. Upload a permitted, de-identified research image. Select and confirm its specialty.
3. If trained weights are configured, run the experimental analysis. Show boxes for detection or the research class for classification. If weights are absent, show “Model not configured” and explain the next training step.
4. Open AI Chatbot. Select English, Hindi or Telugu and ask a general question. If an experimental output exists, request its grounded educational explanation.
5. Open Model Performance. Explain the dataset, task and limitations. Show metrics only if a matching evaluation has been run.
6. Open Research Report and download the JSON summary. Close with the limits and next steps.

## Preparation

- Start the app from the same PowerShell window that contains the Gemini key.
- Test internet access for chat before presenting.
- Use only permitted, de-identified research images. Never use patient data for a public demo.
- If no trained model is available, present the configuration and honest empty state. Do not claim detection or classification performance.
- If you have trained weights, verify the checkpoint, manifest, class ordering and evaluation file before the demo.
- Keep a local copy of the project and documentation. Audio depends on the browser and optional local model.
