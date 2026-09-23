import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / 'tomato'))
import app as tomato_app


def write_jsonl(file_path, rows):
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def read_jsonl(file_path):
    with open(file_path, 'r', encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(tomato_app, 'BASE_DIR', tmp_path)
    tomato_app.app.config.update(TESTING=True, SECRET_KEY='test-secret')
    with tomato_app.app.test_client() as test_client:
        yield test_client


def test_submit_order_recomputes_total_from_product_data(client, monkeypatch, tmp_path):
    product = {'id': 1, 'name': 'Phân hữu cơ', 'price': 100000, 'stock': 10}
    monkeypatch.setattr(tomato_app, 'get_product_by_id', lambda product_id: product)
    monkeypatch.setattr(tomato_app, 'get_product_available_stock', lambda *args, **kwargs: 10)
    monkeypatch.setattr(tomato_app, 'update_product_stock', lambda *args, **kwargs: product)
    monkeypatch.setattr(tomato_app, 'send_low_stock_alert', lambda *args, **kwargs: None)

    response = client.post('/api/order/submit', json={
        'customer_name': 'Tester',
        'items': [{'id': 1, 'name': 'Giá giả', 'price': 1, 'quantity': 2}],
        'shipping': 15000,
        'discount': 5000,
        'subtotal': 1,
        'total': 1,
    })

    assert response.status_code == 200
    order = read_jsonl(tmp_path / 'data' / 'orders.jsonl')[0]
    assert order['subtotal'] == 200000
    assert order['total'] == 210000
    assert order['items'][0]['price'] == 100000


def test_create_payment_requires_existing_order_and_exact_amount(client, tmp_path):
    write_jsonl(tmp_path / 'data' / 'orders.jsonl', [{
        'id': 'ORDER1', 'user_id': '', 'total': 210000, 'status': 'pending'
    }])

    missing = client.post('/api/payment/create', json={
        'order_id': 'MISSING', 'amount': 210000, 'payment_method': 'cod'
    })
    wrong_amount = client.post('/api/payment/create', json={
        'order_id': 'ORDER1', 'amount': 1, 'payment_method': 'cod'
    })
    valid = client.post('/api/payment/create', json={
        'order_id': 'ORDER1', 'amount': 210000, 'payment_method': 'cod'
    })

    assert missing.status_code == 404
    assert wrong_amount.status_code == 400
    assert valid.status_code == 200
    assert valid.get_json()['payment_method'] == 'cod'


def test_care_schedule_completion_advances_recurring_task(client, tmp_path):
    due = (datetime.utcnow() + timedelta(days=1)).isoformat()
    with client.session_transaction() as session:
        session['user_id'] = 'user-1'

    created = client.post('/api/care/schedule', json={
        'title': 'Tưới cà chua',
        'task_type': 'water',
        'frequency': 'weekly',
        'next_due': due,
    })
    schedule_id = created.get_json()['schedule']['id']

    completed = client.post('/api/care/schedule', json={
        'id': schedule_id,
        'action': 'complete',
    })

    assert completed.status_code == 200
    schedule = completed.get_json()['schedule']
    assert schedule['active'] is True
    assert schedule['completed'] is False
    assert schedule['next_due'] > due


def test_care_delete_preserves_other_users(client, tmp_path):
    write_jsonl(tmp_path / 'data' / 'care_schedules.jsonl', [
        {'id': 'mine', 'user_id': 'user-1', 'next_due': datetime.utcnow().isoformat()},
        {'id': 'other', 'user_id': 'user-2', 'next_due': datetime.utcnow().isoformat()},
    ])
    with client.session_transaction() as session:
        session['user_id'] = 'user-1'

    response = client.delete('/api/care/schedule?id=mine')

    assert response.status_code == 200
    remaining = read_jsonl(tmp_path / 'data' / 'care_schedules.jsonl')
    assert [item['id'] for item in remaining] == ['other']


def test_care_get_creates_one_due_notification_per_day(client, tmp_path):
    write_jsonl(tmp_path / 'data' / 'care_schedules.jsonl', [{
        'id': 'due-task',
        'user_id': 'user-1',
        'title': 'Tưới cây',
        'next_due': datetime.utcnow().isoformat(),
        'active': True,
    }])
    with client.session_transaction() as session:
        session['user_id'] = 'user-1'

    first = client.get('/api/care/schedule')
    second = client.get('/api/care/schedule')

    assert first.get_json()['reminders_created'] == 1
    assert second.get_json()['reminders_created'] == 0
    notifications = read_jsonl(tmp_path / 'data' / 'notifications.jsonl')
    assert len(notifications) == 1


def test_update_order_status_ignores_duplicate_payment(tmp_path, monkeypatch):
    monkeypatch.setattr(tomato_app, 'BASE_DIR', tmp_path)
    write_jsonl(tmp_path / 'data' / 'orders.jsonl', [{
        'id': 'ORDER1', 'status': 'pending', 'total': 100000
    }])

    assert tomato_app.update_order_status('ORDER1', 'paid', {'transaction_id': 'TX1'}) is True
    assert tomato_app.update_order_status('ORDER1', 'paid', {'transaction_id': 'TX1'}) is False
    assert read_jsonl(tmp_path / 'data' / 'orders.jsonl')[0]['status'] == 'paid'
