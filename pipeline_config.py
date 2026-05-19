AIDR_DB = "patient_records.db"
TARGET_SPLIT = "test"

RANDOM_SEED = 1
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

CONF_THRESHOLD = 0.55

MIN_CHUNK_SIZE = 400
MAX_CHUNK_SIZE = 500

EMBED_MODEL = "NbAiLab/nb-sbert-base"
GEN_MODEL = "norallm/normistral-11b-thinking"

EMBEDDINGS_FILE = "chunk_embeddings.npy"
CHUNK_IDS_FILE = "chunk_embedding_chunk_ids.json"

OUTPUT_TABLE = "epikrise_generations"

MAX_NEW_TOKENS = 4096
MODEL_MAX_CONTEXT = 16384
SAFETY_MARGIN = 256


MAX_RAG_RETRIEVED_CHUNKS = 5

GENERIC_RETRIEVAL_QUERY = (
    "Finn journalnotater som er mest relevante for å skrive en epikrise. "
    "Prioriter informasjon om innleggelsesårsak, symptomer, funn, utredning, "
    "behandling, klinisk forløp, vurdering, plan og oppfølging."
)

MAX_QUERY_TERMS = 24
MAX_QUERY_DATES = 4
