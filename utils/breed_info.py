BREED_INFO = {
    "Labrador Retriever": {
        "description": "Friendly, outgoing, high-spirited companions who have more than enough affection to go around for a family looking for a medium-to-large dog.",
        "temperament": "Gentle, intelligent, eager to please",
        "size": "Large (25-36 kg)",
        "origin": "Canada/UK",
        "care": {
            "grooming": "Weekly brushing; bath monthly",
            "exercise": "60-90 min daily; swimming and fetch",
            "feeding": "High-quality diet; watch for obesity",
        },
        "health": [
            "Hip/elbow dysplasia",
            "Progressive retinal atrophy",
            "Obesity-related issues",
        ],
        "emergency_warnings": [
            "Bloat (GDV): sudden distended abdomen, restlessness, unproductive retching",
            "Heatstroke: excessive panting, collapse",
        ],
    },
    "German Shepherd": {
        "description": "Courageous, confident, and intelligent working dog. Extremely versatile and devoted.",
        "temperament": "Loyal, trainable, protective",
        "size": "Large (22-40 kg)",
        "origin": "Germany",
        "care": {
            "grooming": "Regular brushing; heavy seasonal shedding",
            "exercise": "60+ min daily; mental stimulation",
            "feeding": "Balanced diet; joint support advisable",
        },
        "health": ["Hip dysplasia", "Degenerative myelopathy", "EPI"],
        "emergency_warnings": [
            "Bloat (GDV)",
            "Acute hind-limb weakness or paralysis",
        ],
    },
    "Golden Retriever": {
        "description": "Friendly, reliable, and trustworthy family dog. Intelligent and devoted companions.",
        "temperament": "Affectionate, patient, eager",
        "size": "Large (25-34 kg)",
        "origin": "Scotland",
        "care": {
            "grooming": "Brush 2-3x/week; regular ear care",
            "exercise": "60-90 min daily; retrieve games",
            "feeding": "High-quality diet; monitor weight",
        },
        "health": ["Hip/elbow dysplasia", "Cancer risk", "Allergies"],
        "emergency_warnings": ["Bloat (GDV)", "Heat stress"],
    },
    "Beagle": {
        "description": "Small, compact, and hardy hound dogs. Merry and fun-loving companions.",
        "temperament": "Friendly, curious, merry",
        "size": "Small to Medium (9-11 kg)",
        "origin": "England",
        "care": {
            "grooming": "Weekly brushing; regular ear cleaning",
            "exercise": "40-60 min daily; tracking games",
            "feeding": "Portion control essential; prone to obesity",
        },
        "health": ["Epilepsy", "Hip dysplasia", "Ear infections"],
        "emergency_warnings": ["Seizures", "Bloat", "Back injuries"],
    },
    "Poodle": {
        "description": "Exceptionally intelligent and active dogs. Come in three sizes: Standard, Miniature, and Toy.",
        "temperament": "Intelligent, active, elegant",
        "size": "Varies: Toy (2-3kg), Miniature (6-8kg), Standard (20-32kg)",
        "origin": "Germany/France",
        "care": {
            "grooming": "Professional grooming every 6-8 weeks; daily brushing",
            "exercise": "30-60 min daily depending on size",
            "feeding": "High-quality diet appropriate for size",
        },
        "health": ["Progressive retinal atrophy", "Hip dysplasia", "Addison's disease"],
        "emergency_warnings": ["Bloat (Standard)", "Hypoglycemia (Toy)", "Seizures"],
    },
    "Bulldog": {
        "description": "Calm, courageous, and friendly. Dignified and gentle companion.",
        "temperament": "Calm, friendly, courageous",
        "size": "Medium (18-25 kg)",
        "origin": "England",
        "care": {
            "grooming": "Weekly brushing; clean facial wrinkles daily",
            "exercise": "Short walks; avoid heat",
            "feeding": "Portion control; avoid overfeeding",
        },
        "health": ["Breathing problems", "Hip dysplasia", "Cherry eye"],
        "emergency_warnings": ["Heatstroke", "Breathing difficulty", "Bloat"],
    },
    "Rottweiler": {
        "description": "Robust working breed known for guarding livestock and property.",
        "temperament": "Confident, fearless, good-natured",
        "size": "Large (35-60 kg)",
        "origin": "Germany",
        "care": {
            "grooming": "Weekly brushing",
            "exercise": "60+ min daily; training essential",
            "feeding": "High-quality large breed formula",
        },
        "health": ["Hip dysplasia", "Heart conditions", "Cancer"],
        "emergency_warnings": ["Bloat", "Heatstroke", "Collapse"],
    },
    "Yorkshire Terrier": {
        "description": "Small terrier with big personality. Feisty and tenacious.",
        "temperament": "Bold, affectionate, sprightly",
        "size": "Toy (2-3 kg)",
        "origin": "England",
        "care": {
            "grooming": "Daily brushing; professional grooming regularly",
            "exercise": "20-30 min daily",
            "feeding": "Small frequent meals; quality food",
        },
        "health": ["Dental problems", "Luxating patella", "Hypoglycemia"],
        "emergency_warnings": ["Hypoglycemia", "Tracheal collapse", "Injuries from falls"],
    },
    "Boxer": {
        "description": "Fun-loving, bright, active, and loyal family companions.",
        "temperament": "Playful, energetic, loyal",
        "size": "Medium to Large (25-32 kg)",
        "origin": "Germany",
        "care": {
            "grooming": "Weekly brushing; minimal",
            "exercise": "60-90 min daily; high energy",
            "feeding": "Quality diet; multiple meals",
        },
        "health": ["Cancer", "Heart conditions", "Hip dysplasia"],
        "emergency_warnings": ["Bloat", "Heatstroke", "Heart issues"],
    },
    "Dachshund": {
        "description": "Clever, lively, and courageous to the point of rashness. Iconic long body.",
        "temperament": "Curious, friendly, spunky",
        "size": "Small (7-15 kg depending on variety)",
        "origin": "Germany",
        "care": {
            "grooming": "Varies by coat type; regular brushing",
            "exercise": "30-40 min daily; avoid jumping",
            "feeding": "Portion control; obesity prevention",
        },
        "health": ["Intervertebral disc disease", "Dental problems", "Obesity"],
        "emergency_warnings": ["Back pain/paralysis", "Sudden inability to walk", "Bloat"],
    },
}

# Default fallback information
DEFAULT_INFO = {
    "description": "Information coming soon. Please consult breed-specific resources.",
    "temperament": "Varies by breed and individual dog",
    "size": "Varies",
    "origin": "Unknown",
    "care": {
        "grooming": "Regular brushing and hygiene appropriate for coat type",
        "exercise": "Daily exercise appropriate for age, size, and health status",
        "feeding": "Complete and balanced diet; fresh water always available",
    },
    "health": [
        "Schedule regular veterinary checkups",
        "Maintain vaccinations and parasite control",
        "Monitor for breed-specific conditions"
    ],
    "emergency_warnings": [
        "Sudden weakness or collapse",
        "Unproductive retching or bloated abdomen",
        "Seizures",
        "Difficulty breathing",
        "Severe bleeding or trauma",
    ],
}