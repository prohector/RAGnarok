from elasticsearch import Elasticsearch

# Σύνδεση στην τοπική Elasticsearch
es = Elasticsearch(
    "https://localhost:9200",
    basic_auth=("elastic", "Ο_ΚΩΔΙΚΟΣ_ΠΟΥ_ΣΗΜΕΙΩΣΑΤΕ"),
    verify_certs=False  # Για τοπικές δοκιμές
)

# Έλεγχος αν η σύνδεση πέτυχε
if es.ping():
    print("Η Elasticsearch είναι έτοιμη και λειτουργεί!")
else:
    print("Αποτυχία σύνδεσης.")