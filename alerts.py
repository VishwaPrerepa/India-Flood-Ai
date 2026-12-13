"""
Flood alert messages in English, Hindi and 10 state languages, ready to send
by SMS. Used by the web app (app.py).

IMPORTANT: the translations are drafts. Before sending real alerts, have each
one checked by a native speaker. District names stay in English letters.
"""

# Which language people read in each state (Hindi or English where it isn't listed)
STATE_LANGUAGE = {
    "Assam": "অসমীয়া", "West Bengal": "বাংলা", "Tripura": "বাংলা", "Odisha": "ଓଡ଼ିଆ",
    "Tamil Nadu": "தமிழ்", "Puducherry": "தமிழ்", "Andhra Pradesh": "తెలుగు",
    "Telangana": "తెలుగు", "Maharashtra": "मराठी", "Gujarat": "ગુજરાતી",
    "Karnataka": "ಕನ್ನಡ", "Kerala": "മലയാളം", "Punjab": "ਪੰਜਾਬੀ",
    "Meghalaya": "English", "Mizoram": "English", "Nagaland": "English",
    "Manipur": "English", "Arunachal Pradesh": "English", "Sikkim": "English",
}

# For each language: alert titles, the rain sentence, the upstream sentence, advice
ALERT_TEXT = {
    "English": {
        "title": {"Watch": "FLOOD WATCH", "Warning": "FLOOD WARNING", "Severe": "SEVERE FLOOD WARNING"},
        "rain": "About {rain} mm of rain is forecast in your district over the next 7 days.",
        "upstream": " Heavy rain is also expected upstream along your river ({up} mm).",
        "advice": (" Keep documents and medicines in a waterproof bag, know your nearest "
                   "relief shelter, and follow district administration advice."),
    },
    "हिन्दी": {
        "title": {"Watch": "बाढ़ सतर्कता", "Warning": "बाढ़ चेतावनी", "Severe": "गंभीर बाढ़ चेतावनी"},
        "rain": "अगले 7 दिनों में आपके ज़िले में लगभग {rain} मिमी बारिश का अनुमान है।",
        "upstream": " आपकी नदी के ऊपरी इलाकों में भी भारी बारिश ({up} मिमी) का अनुमान है।",
        "advice": (" ज़रूरी दस्तावेज़ और दवाइयाँ वाटरप्रूफ़ थैले में रखें, नज़दीकी राहत शिविर "
                   "की जानकारी रखें और ज़िला प्रशासन की सलाह मानें।"),
    },
    "অসমীয়া": {
        "title": {"Watch": "বান সতৰ্কতা", "Warning": "বানপানীৰ সতৰ্কবাণী",
                  "Severe": "গুৰুতৰ বানপানীৰ সতৰ্কবাণী"},
        "rain": "অহা ৭ দিনত আপোনাৰ জিলাত প্ৰায় {rain} মিলিমিটাৰ বৰষুণৰ পূৰ্বানুমান কৰা হৈছে।",
        "upstream": " আপোনাৰ নদীৰ উজনি অঞ্চলতো ধাৰাসাৰ বৰষুণ ({up} মিমি) হোৱাৰ সম্ভাৱনা আছে।",
        "advice": (" প্ৰয়োজনীয় নথি-পত্ৰ আৰু ঔষধ পানী সোমাব নোৱাৰা বেগত ৰাখক, ওচৰৰ আশ্ৰয় "
                   "শিবিৰৰ বিষয়ে জানি লওক আৰু জিলা প্ৰশাসনৰ পৰামৰ্শ মানি চলক।"),
    },
    "বাংলা": {
        "title": {"Watch": "বন্যা সতর্কতা", "Warning": "বন্যা সতর্কবার্তা",
                  "Severe": "গুরুতর বন্যা সতর্কবার্তা"},
        "rain": "আগামী ৭ দিনে আপনার জেলায় প্রায় {rain} মিলিমিটার বৃষ্টির পূর্বাভাস রয়েছে।",
        "upstream": " আপনার নদীর উজানেও ভারী বৃষ্টির ({up} মিমি) সম্ভাবনা রয়েছে।",
        "advice": (" জরুরি কাগজপত্র ও ওষুধ জলরোধী ব্যাগে রাখুন, নিকটতম ত্রাণ শিবির কোথায় "
                   "জেনে রাখুন এবং জেলা প্রশাসনের নির্দেশ মেনে চলুন।"),
    },
    "ଓଡ଼ିଆ": {
        "title": {"Watch": "ବନ୍ୟା ସତର୍କତା", "Warning": "ବନ୍ୟା ଚେତାବନୀ", "Severe": "ଗୁରୁତର ବନ୍ୟା ଚେତାବନୀ"},
        "rain": "ଆଗାମୀ ୭ ଦିନରେ ଆପଣଙ୍କ ଜିଲ୍ଲାରେ ପ୍ରାୟ {rain} ମିଲିମିଟର ବର୍ଷାର ପୂର୍ବାନୁମାନ ରହିଛି।",
        "upstream": " ଆପଣଙ୍କ ନଦୀର ଉପର ଅଞ୍ଚଳରେ ମଧ୍ୟ ପ୍ରବଳ ବର୍ଷା ({up} ମିମି) ହେବାର ସମ୍ଭାବନା ଅଛି।",
        "advice": (" ଜରୁରୀ କାଗଜପତ୍ର ଓ ଔଷଧ ଜଳରୋଧୀ ବ୍ୟାଗରେ ରଖନ୍ତୁ, ନିକଟତମ ଆଶ୍ରୟସ୍ଥଳ ବିଷୟରେ "
                   "ଜାଣି ରଖନ୍ତୁ ଏବଂ ଜିଲ୍ଲା ପ୍ରଶାସନର ପରାମର୍ଶ ମାନନ୍ତୁ।"),
    },
    "தமிழ்": {
        "title": {"Watch": "வெள்ள கண்காணிப்பு", "Warning": "வெள்ள எச்சரிக்கை",
                  "Severe": "கடுமையான வெள்ள எச்சரிக்கை"},
        "rain": "அடுத்த 7 நாட்களில் உங்கள் மாவட்டத்தில் சுமார் {rain} மி.மீ மழை பெய்யும் என "
                "முன்னறிவிக்கப்பட்டுள்ளது.",
        "upstream": " உங்கள் ஆற்றின் மேல்பகுதியிலும் கனமழை ({up} மி.மீ) எதிர்பார்க்கப்படுகிறது.",
        "advice": (" முக்கிய ஆவணங்களையும் மருந்துகளையும் நீர்புகாத பையில் வைத்திருங்கள், அருகிலுள்ள "
                   "நிவாரண முகாமைத் தெரிந்துகொள்ளுங்கள், மாவட்ட நிர்வாகத்தின் அறிவுரைகளைப் "
                   "பின்பற்றுங்கள்."),
    },
    "తెలుగు": {
        "title": {"Watch": "వరద అప్రమత్తత", "Warning": "వరద హెచ్చరిక", "Severe": "తీవ్ర వరద హెచ్చరిక"},
        "rain": "రాబోయే 7 రోజుల్లో మీ జిల్లాలో సుమారు {rain} మి.మీ వర్షం కురిసే అవకాశం ఉందని అంచనా.",
        "upstream": " మీ నది ఎగువ ప్రాంతాల్లో కూడా భారీ వర్షం ({up} మి.మీ) కురిసే అవకాశం ఉంది.",
        "advice": (" ముఖ్యమైన పత్రాలు, మందులను జలనిరోధక సంచిలో ఉంచండి, సమీపంలోని సహాయ శిబిరం "
                   "ఎక్కడ ఉందో తెలుసుకోండి, జిల్లా యంత్రాంగం సూచనలు పాటించండి."),
    },
    "मराठी": {
        "title": {"Watch": "पूर दक्षता", "Warning": "पूर इशारा", "Severe": "गंभीर पूर इशारा"},
        "rain": "पुढील 7 दिवसांत तुमच्या जिल्ह्यात सुमारे {rain} मिमी पावसाचा अंदाज आहे.",
        "upstream": " तुमच्या नदीच्या वरच्या भागातही मुसळधार पावसाचा ({up} मिमी) अंदाज आहे.",
        "advice": (" महत्त्वाची कागदपत्रे व औषधे जलरोधक पिशवीत ठेवा, जवळचे मदत शिबिर कुठे आहे "
                   "ते जाणून घ्या आणि जिल्हा प्रशासनाच्या सूचनांचे पालन करा."),
    },
    "ગુજરાતી": {
        "title": {"Watch": "પૂર સતર્કતા", "Warning": "પૂર ચેતવણી", "Severe": "ગંભીર પૂર ચેતવણી"},
        "rain": "આગામી 7 દિવસમાં તમારા જિલ્લામાં આશરે {rain} મિમી વરસાદની આગાહી છે.",
        "upstream": " તમારી નદીના ઉપરવાસમાં પણ ભારે વરસાદ ({up} મિમી)ની શક્યતા છે.",
        "advice": (" જરૂરી દસ્તાવેજો અને દવાઓ વોટરપ્રૂફ થેલીમાં રાખો, નજીકના રાહત કેમ્પની "
                   "માહિતી રાખો અને જિલ્લા વહીવટીતંત્રની સૂચનાઓનું પાલન કરો."),
    },
    "ಕನ್ನಡ": {
        "title": {"Watch": "ಪ್ರವಾಹ ಎಚ್ಚರ", "Warning": "ಪ್ರವಾಹ ಎಚ್ಚರಿಕೆ", "Severe": "ತೀವ್ರ ಪ್ರವಾಹ ಎಚ್ಚರಿಕೆ"},
        "rain": "ಮುಂದಿನ 7 ದಿನಗಳಲ್ಲಿ ನಿಮ್ಮ ಜಿಲ್ಲೆಯಲ್ಲಿ ಸುಮಾರು {rain} ಮಿ.ಮೀ ಮಳೆಯಾಗುವ ಮುನ್ಸೂಚನೆ ಇದೆ.",
        "upstream": " ನಿಮ್ಮ ನದಿಯ ಮೇಲ್ಭಾಗದ ಪ್ರದೇಶಗಳಲ್ಲೂ ಭಾರೀ ಮಳೆ ({up} ಮಿ.ಮೀ) ನಿರೀಕ್ಷಿಸಲಾಗಿದೆ.",
        "advice": (" ಮುಖ್ಯ ದಾಖಲೆಗಳು ಮತ್ತು ಔಷಧಿಗಳನ್ನು ಜಲನಿರೋಧಕ ಚೀಲದಲ್ಲಿ ಇಡಿ, ಹತ್ತಿರದ ಪರಿಹಾರ "
                   "ಶಿಬಿರ ಎಲ್ಲಿದೆ ಎಂದು ತಿಳಿದುಕೊಳ್ಳಿ ಮತ್ತು ಜಿಲ್ಲಾಡಳಿತದ ಸೂಚನೆಗಳನ್ನು ಪಾಲಿಸಿ."),
    },
    "മലയാളം": {
        "title": {"Watch": "വെള്ളപ്പൊക്ക ജാഗ്രത", "Warning": "വെള്ളപ്പൊക്ക മുന്നറിയിപ്പ്",
                  "Severe": "ഗുരുതര വെള്ളപ്പൊക്ക മുന്നറിയിപ്പ്"},
        "rain": "അടുത്ത 7 ദിവസത്തിനുള്ളിൽ നിങ്ങളുടെ ജില്ലയിൽ ഏകദേശം {rain} മി.മീ മഴ "
                "പ്രവചിക്കപ്പെട്ടിരിക്കുന്നു.",
        "upstream": " നിങ്ങളുടെ നദിയുടെ മുകൾഭാഗങ്ങളിലും കനത്ത മഴ ({up} മി.മീ) പ്രതീക്ഷിക്കുന്നു.",
        "advice": (" പ്രധാന രേഖകളും മരുന്നുകളും വെള്ളം കടക്കാത്ത ബാഗിൽ സൂക്ഷിക്കുക, അടുത്തുള്ള "
                   "ദുരിതാശ്വാസ ക്യാമ്പ് എവിടെയാണെന്ന് അറിഞ്ഞുവയ്ക്കുക, ജില്ലാ ഭരണകൂടത്തിന്റെ "
                   "നിർദ്ദേശങ്ങൾ പാലിക്കുക."),
    },
    "ਪੰਜਾਬੀ": {
        "title": {"Watch": "ਹੜ੍ਹ ਚੌਕਸੀ", "Warning": "ਹੜ੍ਹ ਚੇਤਾਵਨੀ", "Severe": "ਗੰਭੀਰ ਹੜ੍ਹ ਚੇਤਾਵਨੀ"},
        "rain": "ਅਗਲੇ 7 ਦਿਨਾਂ ਵਿੱਚ ਤੁਹਾਡੇ ਜ਼ਿਲ੍ਹੇ ਵਿੱਚ ਲਗਭਗ {rain} ਮਿ.ਮੀ. ਮੀਂਹ ਦੀ ਭਵਿੱਖਬਾਣੀ ਹੈ।",
        "upstream": " ਤੁਹਾਡੇ ਦਰਿਆ ਦੇ ਉਪਰਲੇ ਇਲਾਕਿਆਂ ਵਿੱਚ ਵੀ ਭਾਰੀ ਮੀਂਹ ({up} ਮਿ.ਮੀ.) ਦੀ ਸੰਭਾਵਨਾ ਹੈ।",
        "advice": (" ਜ਼ਰੂਰੀ ਦਸਤਾਵੇਜ਼ ਅਤੇ ਦਵਾਈਆਂ ਵਾਟਰਪਰੂਫ਼ ਥੈਲੇ ਵਿੱਚ ਰੱਖੋ, ਨੇੜਲੇ ਰਾਹਤ ਕੈਂਪ ਬਾਰੇ "
                   "ਜਾਣਕਾਰੀ ਰੱਖੋ ਅਤੇ ਜ਼ਿਲ੍ਹਾ ਪ੍ਰਸ਼ਾਸਨ ਦੀਆਂ ਹਦਾਇਤਾਂ ਦੀ ਪਾਲਣਾ ਕਰੋ।"),
    },
}

STATE_LANGUAGE_OPTION = "State language (auto)"
LANGUAGE_OPTIONS = ["English", "हिन्दी", STATE_LANGUAGE_OPTION]


def language_for(state: str, choice: str) -> str:
    """Which language to write an alert in."""
    if choice != STATE_LANGUAGE_OPTION:
        return choice
    return STATE_LANGUAGE.get(state, "हिन्दी")


def alert_message(row, choice: str) -> str:
    """One alert, e.g. 'FLOOD WARNING, Dhubri (Assam): About 120 mm ...'.
    `row` needs: risk_level, district, state, rain_next_7d, up_rain_next_7d."""
    text = ALERT_TEXT[language_for(row.state, choice)]
    message = f"**{text['title'][row.risk_level]}, {row.district} ({row.state})**: "
    message += text["rain"].format(rain=f"{row.rain_next_7d:.0f}")
    if getattr(row, "up_rain_next_7d", 0) >= 40:
        message += text["upstream"].format(up=f"{row.up_rain_next_7d:.0f}")
    return message + text["advice"]
