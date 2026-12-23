"""A small support knowledge base with labeled questions. All labs use it."""

DOCS = {
    "refund": "Refund policy. A customer can request a refund within 30 days of purchase. "
              "The finance team returns the money to the original payment card in 5 business days.",
    "shipping": "Shipping times. Standard delivery takes 4 to 6 days. Express delivery takes 1 day. "
                "Parcels to islands take 3 more days.",
    "password": "Password reset. Open the login page and select Forgot Password. "
                "The reset link expires after 15 minutes.",
    "e4012": "Error E4012. This code appears when the card processor rejects a payment. "
             "Ask the customer to use a different card or to call the bank.",
    "e5003": "Error E5003. This code appears when the export job has more than 10000 rows. "
             "Divide the export into smaller files.",
    "plans": "Subscription plans. The Basic plan costs 10 dollars each month. "
             "The Pro plan costs 25 dollars each month and includes priority support.",
    "cancel": "Cancel a subscription. Open Settings, then Billing, then select Cancel plan. "
              "Access continues to the end of the paid month.",
    "privacy": "Personal data. We delete account data 90 days after an account closes. "
               "A customer can request a copy of the data at any time.",
    "sso": "Single sign-on. Administrators connect an identity provider with SAML. "
           "Single sign-on is available on the Enterprise plan.",
    "api": "API limits. Each key can send 100 requests each minute. "
           "The service returns status 429 when a key sends too many requests.",
}

# (question, ids of the relevant documents)
GOLDEN = [
    ("How many days do I have to request a refund?", {"refund"}),
    ("When does the money return to my card?", {"refund"}),
    ("How long does express delivery take?", {"shipping"}),
    ("The reset link for my login expired", {"password"}),
    ("What does E4012 mean?", {"e4012"}),
    ("E5003 on a large export", {"e5003"}),
    ("How much does the Pro plan cost each month?", {"plans"}),
    ("I want to stop my subscription", {"cancel"}),
    ("When do you delete personal data?", {"privacy"}),
    ("Connect SAML for administrators", {"sso"}),
    ("Why do I get status 429?", {"api"}),
    ("The bank rejects a payment card", {"e4012"}),
]
