# Fasal Dost AI · one-screen flow

```mermaid
flowchart TD
    A["Choose Roman Urdu or English"] --> B{"Input"}
    B -->|Live| C["Select crop and nearest city"]
    C --> D["Upload or photograph one leaf"]
    D --> E["1 · Groq vision assessment"]
    E -->|Service error| F["Spoken error and optional separate demo"]
    E -->|Valid output| G["2 · Check 24 hourly rain probabilities"]
    B -->|Saved demo| H["Load photo, example score and weather"]
    H --> I["3 · Select bilingual care card"]
    G --> I
    I --> J{"Match quality"}
    J -->|Unclear or under 60| K["Retake and consult an officer"]
    J -->|Healthy looking| L["Observe without a spray recommendation"]
    J -->|Possible disease| M["Three actions and weather caution"]
    M --> N["Play spoken guidance and show card"]
    K --> N
    L --> N
    N --> O["Replay, save MP3 or start again"]
```

## Implementation

Vision is a Groq model call. Weather is a deterministic Open-Meteo lookup with 15-minute caching. Care is a rule-based lookup against six paired cards with special paths for healthy and unresolved cases. The app does not generate chemical recommendations. Demo mode reads local data with no live model or forecast calls. The host assembles pre-generated speech segments in memory. A farmer can listen to qualitative confidence, severity, actions and warnings without reading numbers. Percentages on screen are indicative only.
