"""Transactional storage for orders, inventory and wallet balances."""

import json
import sqlite3
from contextlib import closing, contextmanager


LEGACY_COLLECTIONS = {
    'products': 'id',
    'orders': 'id',
    'wallets': 'user_id',
    'wallet_transactions': 'id',
}

CARE_AND_RETURNS_COLLECTIONS = {
    'care_schedules': 'id',
    'notifications': 'id',
    'crops': 'id',
    'yield_predictions': 'id',
    'order_return_requests': 'id',
}
SCHEMA_VERSION = 3

_LEGACY_LEAF_PHOTO = 'uploaded/consultations/consultation_e1f79f10_29.JPG'
_SAMPLE_PRODUCT_IMAGES = {
    1: ('Thuốc trừ sâu sinh học', _LEGACY_LEAF_PHOTO, 'bio-insecticide'),
    2: ('Thuốc trừ nấm Septoria', 'uploaded/compare_a6bf028e.png', 'septoria-fungicide'),
    3: ('Thuốc trừ Early Blight', _LEGACY_LEAF_PHOTO, 'early-blight-fungicide'),
    4: ('Phân bón NPK 16-16-8', 'images/not_tomato_samples/20251118_165543_not_tomato.png', 'npk-16-16-8'),
    5: ('Phân bón lá vi lượng', 'uploaded/last_input.png', 'foliar-micronutrients'),
    6: ('Thuốc trừ Late Blight', _LEGACY_LEAF_PHOTO, 'late-blight-fungicide'),
    7: ('Phân bón hữu cơ vi sinh', _LEGACY_LEAF_PHOTO, 'organic-fertilizer'),
    8: ('Thuốc trừ Bacterial Spot', _LEGACY_LEAF_PHOTO, 'bacterial-spot-treatment'),
    9: ('Kích thích sinh trưởng', 'uploaded/batch_d101ca10_4_30.JPG', 'plant-growth-stimulant'),
    10: ('Dụng cụ phun thuốc cầm tay', 'uploaded/compare_9d77bf08.png', 'hand-sprayer-2l'),
    11: ('Thuốc trừ Spider Mites', _LEGACY_LEAF_PHOTO, 'spider-mite-treatment'),
    12: ('Găng tay làm vườn', 'uploaded/last_input.png', 'garden-gloves'),
}


def owned_record_key(user_id, record_id):
    return json.dumps([user_id, record_id], separators=(',', ':'))


class CommerceStore:
    def __init__(self, connection):
        self.connection = connection

    def get(self, collection, record_id):
        row = self.connection.execute(
            'SELECT payload FROM records WHERE collection = ? AND id = ?',
            (collection, str(record_id)),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def list(self, collection):
        rows = self.connection.execute(
            'SELECT payload FROM records WHERE collection = ? ORDER BY rowid',
            (collection,),
        )
        return [json.loads(row[0]) for row in rows]

    def put(self, collection, record_id, record):
        self.connection.execute(
            '''INSERT INTO records (collection, id, payload) VALUES (?, ?, ?)
               ON CONFLICT (collection, id) DO UPDATE SET payload = excluded.payload''',
            (collection, str(record_id), json.dumps(record, ensure_ascii=False, allow_nan=False)),
        )

    def delete(self, collection, record_id):
        self.connection.execute(
            'DELETE FROM records WHERE collection = ? AND id = ?', (collection, str(record_id))
        )


def _import_legacy_records(store, data_dir, collections):
    for collection, id_field in collections.items():
        path = data_dir / f'{collection}.jsonl'
        if not path.is_file():
            continue
        with path.open(encoding='utf-8-sig') as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    # Older JSONL writers could store non-finite numbers.
                    record = json.loads(line, parse_constant=lambda _: None)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict) or record.get(id_field) is None:
                    continue
                key = record[id_field]
                if collection in {'care_schedules', 'crops'}:
                    key = owned_record_key(record.get('user_id'), key)
                store.put(collection, key, record)


def _replace_sample_product_images(store):
    for product_id, (name, old_image, filename) in _SAMPLE_PRODUCT_IMAGES.items():
        product = store.get('products', product_id)
        if product and product.get('name') == name and product.get('image') in (old_image, 'images/tomato.jpg'):
            product['image'] = f'images/products/illustration-{filename}.webp'
            store.put('products', product_id, product)


def _initialize(store, data_dir):
    connection = store.connection
    version = connection.execute('PRAGMA user_version').fetchone()[0]
    if version == 0:
        connection.execute(
            '''CREATE TABLE records (
                   collection TEXT NOT NULL,
                   id TEXT NOT NULL,
                   payload TEXT NOT NULL,
                   PRIMARY KEY (collection, id)
               )'''
        )
        _import_legacy_records(store, data_dir, LEGACY_COLLECTIONS)
    if version < 2:
        _import_legacy_records(store, data_dir, CARE_AND_RETURNS_COLLECTIONS)
    if version < 3:
        _replace_sample_product_images(store)
        connection.execute('PRAGMA user_version = 3')


@contextmanager
def commerce_store(data_dir, *, write=False):
    data_dir.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(data_dir / 'commerce.sqlite3', timeout=15)) as connection:
        with connection:
            if write or connection.execute('PRAGMA user_version').fetchone()[0] < SCHEMA_VERSION:
                connection.execute('BEGIN IMMEDIATE')
            store = CommerceStore(connection)
            _initialize(store, data_dir)
            yield store
