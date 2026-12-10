import base64
import hashlib
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / 'tomato'))
import app as tomato_app
from utils import generate_gradcam
from safe_markup import render_markdown


def write_jsonl(file_path, rows):
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(tomato_app, 'BASE_DIR', tmp_path)
    tomato_app.app.config.update(TESTING=True, SECRET_KEY='test-secret')
    with tomato_app.app.test_client() as test_client:
        yield test_client


CUSTOMER = {
    'customer_name': 'Tester',
    'customer_phone': '0900000000',
    'customer_address': '12 Test Street',
}


def test_submit_order_recomputes_total_from_product_data(client, tmp_path):
    tomato_app.save_product({'id': 1, 'name': 'Phân hữu cơ', 'price': 100000, 'stock': 10})
    write_jsonl(tmp_path / 'data' / 'coupons.jsonl', [{
        'code': 'SHIP', 'discount_type': 'shipping', 'discount_value': 30000,
    }])

    response = client.post('/api/order/submit', json={
        **CUSTOMER,
        'items': [{'id': 1, 'name': 'Giá giả', 'price': 1, 'quantity': 2}],
        'shipping': 15000,
        'discount': 5000,
        'coupon_code': 'SHIP',
        'subtotal': 1,
        'total': 1,
    })

    assert response.status_code == 200
    order = tomato_app.load_orders()[0]
    assert order['subtotal'] == 200000
    assert order['shipping'] == 30000
    assert order['discount'] == 30000
    assert order['total'] == response.get_json()['total'] == 200000
    assert order['items'][0]['price'] == 100000
    assert tomato_app.get_product_by_id(1)['stock'] == 8


def test_create_payment_requires_existing_order_and_exact_amount(client, tmp_path):
    write_jsonl(tmp_path / 'data' / 'orders.jsonl', [{
        'id': 'ORDER1', 'user_id': 'buyer', 'total': 210000, 'status': 'pending'
    }])
    with client.session_transaction() as session:
        session['user_id'] = 'buyer'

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
    assert tomato_app.load_care_schedule('user-1') == []
    remaining = tomato_app.load_care_schedule('user-2')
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
        session['user_email'] = 'tester@example.com'

    first = client.get('/api/care/schedule')
    second = client.get('/api/care/schedule')

    assert first.get_json()['reminders_created'] == 1
    assert second.get_json()['reminders_created'] == 0
    notifications = tomato_app.get_user_notifications('user-1')
    assert len(notifications) == 1


def test_care_reminders_use_due_instant_and_each_task_id(client):
    now = datetime.now(timezone.utc)
    with client.session_transaction() as session:
        session['user_id'] = 'grower'
    for _ in range(2):
        response = client.post('/api/care/schedule', json={
            'title': 'Tưới', 'next_due': (now + timedelta(hours=6)).isoformat(),
        })
        assert response.status_code == 200

    assert tomato_app.create_due_care_notifications('grower', now=now) == 0
    at_due = now + timedelta(hours=6)
    assert tomato_app.create_due_care_notifications('grower', now=at_due) == 2
    assert tomato_app.create_due_care_notifications('grower', now=at_due) == 0
    assert len(tomato_app.get_user_notifications('grower')) == 2


def test_order_payment_is_applied_once(client, tmp_path):
    write_jsonl(tmp_path / 'data' / 'orders.jsonl', [{
        'id': 'ORDER1', 'status': 'pending', 'total': 100000, 'payment_method': 'momo',
    }])
    payment = {'order_id': 'ORDER1', 'amount': 100000, 'status': 'success', 'transaction_id': 'TX1'}

    assert tomato_app.apply_payment_notification('momo', payment)[0] == 'applied'
    assert tomato_app.apply_payment_notification('momo', payment)[0] == 'duplicate'
    assert tomato_app.get_order_by_id('ORDER1')['status'] == 'paid'


def test_two_orders_cannot_reserve_the_same_stock(client):
    tomato_app.save_product({'id': 1, 'name': 'Phân hữu cơ', 'price': 100000, 'stock': 1})

    def checkout():
        with tomato_app.app.test_client() as worker:
            return worker.post('/api/order/submit', json={
                **CUSTOMER, 'items': [{'id': 1, 'quantity': 1}],
            }).status_code

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(lambda _: checkout(), range(2)))

    assert sorted(results) == [200, 400]
    assert len(tomato_app.load_orders()) == 1
    assert tomato_app.get_product_by_id(1)['stock'] == 0


def test_checkout_retries_and_cancel_restore_inventory(client):
    tomato_app.save_product({'id': 1, 'name': 'Phân hữu cơ', 'price': 100000, 'stock': 1})
    with client.session_transaction() as session:
        session['user_id'] = 'buyer'
    payload = {
        **CUSTOMER, 'items': [{'id': 1, 'quantity': 1}], 'checkout_token': 'abcdef0123456789',
    }
    first = client.post('/api/order/submit', json=payload).get_json()
    retry = client.post('/api/order/submit', json=payload).get_json()
    assert first == retry
    assert len(tomato_app.load_orders()) == 1

    response = client.post(f"/api/order/{first['order_id']}/cancel")
    assert response.status_code == 200
    product = tomato_app.get_product_by_id(1)
    assert (product['stock'], product['sold']) == (1, 0)


def test_wallet_topup_credits_once_after_gateway_notification(client, monkeypatch):
    monkeypatch.setitem(tomato_app.app.config, 'WALLET_DEMO_MODE', False)
    with client.session_transaction() as session:
        session['user_id'] = 'buyer'
    monkeypatch.setattr(tomato_app, 'create_gateway_payment_url', lambda *args: 'https://payment.example.test')
    topup = client.post('/api/wallet/topup', json={'payment_method': 'momo', 'amount': 10000})
    assert topup.status_code == 200
    assert tomato_app.get_user_wallet('buyer')['balance'] == 0

    reference = topup.get_json()['transaction_id']
    payment = {'order_id': reference, 'amount': 10000, 'status': 'success', 'transaction_id': 'TOPUP1'}
    assert tomato_app.apply_payment_notification('momo', payment)[0] == 'applied'
    assert tomato_app.apply_payment_notification('momo', payment)[0] == 'duplicate'
    assert tomato_app.get_user_wallet('buyer')['balance'] == 10000
    assert len(tomato_app.load_wallet_transactions('buyer')) == 1


def test_momo_success_code_from_browser_query_is_accepted(monkeypatch):
    gateway = tomato_app.MoMoPayment('partner', 'access', 'secret', '', '', '')
    monkeypatch.setattr(gateway, '_create_signature', lambda data: 'test-fixture')
    verified, _, payment = gateway.verify_payment({
        'partnerCode': 'partner',
        'orderId': 'ORDER1',
        'transId': '1',
        'amount': '100000',
        'resultCode': '0',
        'signature': 'test-fixture',
    })
    assert verified
    assert payment['status'] == 'success'
    assert payment['amount'] == 100000


def test_dashboard_and_achievements_use_current_prediction_schema(client):
    user = tomato_app.create_user('dashboard@example.test', 'test password', 'Dashboard Test')
    with client.session_transaction() as session:
        session['user_id'] = user['id']
    tomato_app.save_prediction_history({
        'user_id': user['id'],
        'model_name': 'VGG19',
        'predicted_label': 'Tomato_healthy',
        'probability': 0.99,
        'severity': {'level': 'healthy'},
    })

    assert client.get('/dashboard').status_code == 200
    dashboard = client.get('/api/dashboard/farmer').get_json()['dashboard']
    assert dashboard['overview']['health_score'] == 100
    assert dashboard['model_stats'] == [{'model': 'VGG19', 'usage': 1}]
    assert dashboard['severity_distribution'] == [{'severity': 'healthy', 'count': 1}]
    assert 'first_scan' in tomato_app.check_and_award_achievements(user['id'], 'scan')
    assert client.get('/api/achievements').get_json()['total_unlocked'] == 1


def test_webcam_uses_shared_preprocessing_and_serializable_quality(client, monkeypatch):
    labels = tomato_app.CLASS_NAMES
    inputs = []

    class Model:
        def predict(self, tensor, verbose=0):
            inputs.append(tensor)
            return tomato_app.np.full((1, len(labels)), 0.1)

    monkeypatch.setattr(tomato_app, 'load_model_by_name', lambda *args: (Model(), labels))
    monkeypatch.setattr(tomato_app, 'calculate_severity_assessment', lambda *args, **kwargs: None)
    frame = tomato_app.np.full((120, 168, 3), [15, 180, 90], dtype=tomato_app.np.uint8)
    image = base64.b64encode(tomato_app.cv2.imencode('.png', frame)[1]).decode()

    response = client.post('/api/webcam_predict', json={'image': image, 'pipeline': 'average_hsv'})
    assert response.status_code == 200
    assert isinstance(response.get_json()['image_quality']['is_good'], bool)
    expected = tomato_app.preprocess_image_for_model(frame, 'average_hsv')
    assert tomato_app.np.allclose(inputs[0], expected)


def test_gradcam_follows_a_frozen_nested_backbone():
    keras = tomato_app.tf.keras
    backbone_input = keras.Input(shape=(8, 8, 3))
    features = keras.layers.Conv2D(2, 3, padding='same', kernel_initializer='ones')(backbone_input)
    pooled = keras.layers.MaxPooling2D()(features)
    backbone = keras.Model(backbone_input, pooled)
    backbone.trainable = False

    image_input = keras.Input(shape=(8, 8, 3))
    image = keras.layers.Rescaling(0.5)(image_input)
    pooled_features = keras.layers.GlobalAveragePooling2D()(backbone(image))
    scores = keras.layers.Dense(2, kernel_initializer='ones')(pooled_features)
    model = keras.Model(image_input, scores)
    frame = tomato_app.np.ones((1, 8, 8, 3), dtype=tomato_app.np.float32)

    heatmap = generate_gradcam(model, frame, pred_index=0)
    assert heatmap.shape == (8, 8)
    assert tomato_app.np.isfinite(heatmap).all()
    assert heatmap.max() == 1.0


def test_crop_yield_converts_hectares():
    estimate = tomato_app.calculate_yield_prediction({'area': '2 hecta', 'variety': 'cherry'})
    assert estimate['factors']['area_m2'] == 20000
    assert estimate['estimated_kg'] == 50000


def test_harvested_crop_uses_actual_and_keeps_forecast_history(client, tmp_path):
    write_jsonl(tmp_path / 'data' / 'crops.jsonl', [{
        'id': 'crop1', 'user_id': 'grower', 'status': 'growing',
        'crop_name': 'Cherry', 'variety': 'cherry', 'area': '500 m2',
    }])
    with client.session_transaction() as session:
        session['user_id'] = 'grower'
    forecast = client.post('/api/crops/crop1/predict-yield').get_json()['prediction']
    assert forecast['estimated_kg'] == 1250
    recorded = client.post('/api/crops/crop1/actual-yield', json={'yield_kg': 0})
    assert recorded.status_code == 200
    assert recorded.get_json()['accuracy_pct'] == -100
    actual = client.post('/api/crops/crop1/predict-yield')
    assert actual.status_code == 200
    assert actual.get_json()['prediction']['is_actual']
    assert actual.get_json()['prediction']['estimated_kg'] == 0
    corrected = client.post('/api/crops/crop1/actual-yield', json={'yield_kg': 1000})
    assert corrected.status_code == 200
    analytics = client.get('/api/analytics/yield-comparison').get_json()
    assert analytics['stats']['total_harvests'] == 1
    assert analytics['stats']['mean_absolute_error_pct'] == 20
    assert analytics['comparisons'][0]['predicted_kg'] == 1250


def test_membership_uses_settled_orders_net_of_refunds(client, tmp_path):
    write_jsonl(tmp_path / 'data' / 'orders.jsonl', [
        {'id': 'paid', 'user_id': 'buyer', 'total': 5000000, 'status': 'delivered', 'payment_method': 'cod'},
        {'id': 'pending', 'user_id': 'buyer', 'total': 5000000, 'status': 'pending'},
        {'id': 'cancelled', 'user_id': 'buyer', 'total': 5000000, 'status': 'cancelled'},
    ])
    write_jsonl(tmp_path / 'data' / 'order_return_requests.jsonl', [{
        'id': 'refund1', 'user_id': 'buyer', 'order_id': 'paid',
        'action': 'refund', 'status': 'received', 'refund_amount': 5000000,
    }])
    assert tomato_app.get_user_membership_tier('buyer') == 'silver'
    result = tomato_app.update_return_request_status('refund1', 'refunded', refund_amount=1000000)
    retry = tomato_app.update_return_request_status('refund1', 'refunded', refund_amount=1000000)
    assert result[0] and retry[0]
    assert len(tomato_app.load_wallet_transactions('buyer')) == 1
    assert tomato_app.get_user_order_metrics('buyer') == {'total_orders': 1, 'total_spent': 4000000}
    assert tomato_app.get_user_membership_tier('buyer') == 'bronze'


def test_expired_unstarted_checkout_restores_stock_and_records_late_payment(client, monkeypatch):
    tomato_app.save_product({'id': 1, 'name': 'Sample', 'price': 100000, 'stock': 1})
    monkeypatch.setattr(tomato_app, 'momo_payment', object())
    response = client.post('/api/order/submit', json={
        **CUSTOMER, 'payment_method': 'momo', 'items': [{'id': 1, 'quantity': 1}],
    })
    order_id = response.get_json()['order_id']
    future = datetime.now(timezone.utc) + timedelta(hours=1)
    assert tomato_app.expire_pending_checkouts(now=future) == 1
    assert tomato_app.expire_pending_checkouts(now=future) == 0
    assert tomato_app.get_product_by_id(1)['stock'] == 1
    payment = {'order_id': order_id, 'amount': 130000, 'status': 'success', 'transaction_id': 'test-payment'}
    assert tomato_app.apply_payment_notification('momo', payment)[0] == 'review'
    assert tomato_app.get_order_by_id(order_id)['payment_review_required']
    assert tomato_app.get_order_by_id(order_id)['status'] == 'cancelled'
    assert tomato_app.apply_payment_notification('momo', payment)[0] == 'duplicate'


def test_label_index_mapping_comes_from_the_model_sidecar(client, tmp_path, monkeypatch):
    model = tmp_path / 'trained.keras'
    (tmp_path / 'labels.json').write_text('["shared"]', encoding='utf-8')
    sidecar = model.with_suffix('.labels.json')
    sidecar.write_text('{"healthy": 1, "early_blight": 0}', encoding='utf-8')
    assert tomato_app._find_class_names_for_model(model) == ['early_blight', 'healthy']
    sidecar.write_text('{"healthy": 1, "early_blight": 1}', encoding='utf-8')
    with pytest.raises(tomato_app.ModelError):
        tomato_app._find_class_names_for_model(model)
    isolated = tmp_path / 'elsewhere' / 'trained.keras'
    monkeypatch.setitem(tomato_app.app.config, 'REQUIRE_MODEL_LABELS', True)
    with pytest.raises(tomato_app.ModelError):
        tomato_app._find_class_names_for_model(isolated)


def test_wiki_markdown_keeps_content_and_discards_unapproved_markup():
    text = '**Tiêu đề**\n\n<span data-example="sample">Văn bản</span>'
    rendered = str(render_markdown(text))
    assert '<strong>Tiêu đề</strong>' in rendered
    assert 'Văn bản' in rendered
    assert '<span' not in rendered


def test_successful_legacy_login_upgrades_password_hash(client):
    password = 'test legacy password'
    user = tomato_app.create_user('legacy@example.test', password, 'Legacy User')
    old_hash = hashlib.sha256(password.encode()).hexdigest()
    tomato_app.update_user_field(user['id'], 'password', old_hash)

    response = client.post('/login', data={'email': user['email'], 'password': password})
    assert response.status_code == 302
    assert response.location == '/profile'
    new_hash = tomato_app.get_user_by_id(user['id'])['password']
    assert new_hash != old_hash
    assert tomato_app.check_password_hash(new_hash, password)


def test_profile_avatar_upload_saves_normalized_image(client, tmp_path):
    write_jsonl(tmp_path / 'data' / 'users.jsonl', [{
        'id': 'user-1', 'email': 'tester@example.com', 'full_name': 'Tester',
    }])
    with client.session_transaction() as session:
        session['user_id'] = 'user-1'
        session['user_email'] = 'tester@example.com'

    image = tomato_app.Image.new('RGB', (32, 32), color='red')
    image_buffer = io.BytesIO()
    image.save(image_buffer, format='PNG')
    image_buffer.seek(0)

    response = client.post('/profile/avatar', data={
        'avatar': (image_buffer, 'profile.png'),
    }, follow_redirects=True)

    assert response.status_code == 200
    avatar_path = tomato_app.load_users()[0]['avatar']
    saved_image = tmp_path / 'static' / avatar_path
    assert avatar_path.startswith('uploaded/avatars/')
    assert f'/static/{avatar_path}'.encode() in response.data
    assert saved_image.is_file()
    with tomato_app.Image.open(saved_image) as saved:
        assert saved.format == 'JPEG'
        assert saved.size == (32, 32)


def test_profile_avatar_upload_rejects_non_image(client, tmp_path):
    write_jsonl(tmp_path / 'data' / 'users.jsonl', [{
        'id': 'user-1', 'email': 'tester@example.com', 'full_name': 'Tester',
        'avatar': 'uploaded/avatars/previous.jpg',
    }])
    with client.session_transaction() as session:
        session['user_id'] = 'user-1'

    response = client.post('/profile/avatar', data={
        'avatar': (io.BytesIO(b'not an image'), 'profile.jpg'),
    })

    assert response.status_code == 302
    assert tomato_app.load_users()[0]['avatar'] == 'uploaded/avatars/previous.jpg'
