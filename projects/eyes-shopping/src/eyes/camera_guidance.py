"""Transient local OCR framing hints, never food decisions or cloud calls."""
import io
from statistics import median
from PIL import Image
from .ocr import read_image


def inspect_frame(data, additional=False):
    with Image.open(io.BytesIO(data)) as image:
        width, height = image.size
        if width * height > 1_500_000 or min(width, height) < 64:
            raise ValueError('촬영 안내용 이미지 크기가 맞지 않습니다.')
        image = image.convert('RGB')
        image.thumbnail((960, 960))
        width, height = image.size
        stream = io.BytesIO()
        image.save(stream, format='JPEG', quality=85)
    ocr = read_image(stream.getvalue(), cache=False)
    lines = [x for x in ocr['lines'] if x.get('confidence', 0) >= .8 and len(x['text'].strip()) >= 2]
    def answer(code, message, ready=False):
        return {'code': code, 'message': message, 'ready': ready, 'engine': 'local-ocr', 'text_lines': len(lines)}
    from .front_orientation import sideways_text
    if sideways_text(ocr):
        return answer('rotated_text','글자가 옆으로 놓여 있어요. 상품을 90도 돌려 글자가 가로가 되도록 맞춘 뒤, 카메라 앞에서 잠시 멈춰 주세요.')
    if not lines:
        return answer('no_text', '아직 상품 글자를 읽지 못했어요. 먼저 글자가 있는 면이 카메라를 향하도록 돌려 주세요. 조금씩 가까이 가져온 뒤 잠시 멈춰 주세요.')
    from .shopping import label_visible
    if additional and not label_visible({'lines': lines}):
        return answer('need_label', '지금은 원재료·알레르기 표시가 보이지 않아요. 상품을 돌려 뒷면이나 옆면의 작은 글씨 부분을 카메라에 비춰 주세요.')
    boxes = [x['polygon'] for x in lines]
    left = min(p[0] for box in boxes for p in box)
    right = max(p[0] for box in boxes for p in box)
    top = min(p[1] for box in boxes for p in box)
    bottom = max(p[1] for box in boxes for p in box)
    edges = []
    if left < width * .015:edges.append('오른쪽')
    if right > width * .985:edges.append('왼쪽')
    if top < height * .015:edges.append('아래쪽')
    if bottom > height * .985:edges.append('위쪽')
    if edges:
        return answer('text_edge', '글자가 화면 가장자리에 걸려 있어요. 상품을 카메라에서 조금 멀리 떼어 전체가 들어오게 해 주세요. 글자가 있는 면을 렌즈 정면으로 맞춘 뒤 잠시 멈춰 주세요.')
    if median(max(p[1] for p in b) - min(p[1] for p in b) for b in boxes) < 12:
        return answer('small_text', '글자가 작게 보여요. 상품을 카메라에 조금씩 가까이 가져와 주세요. 표시 면이 카메라를 정면으로 바라보게 세운 뒤 잠시 멈춰 주세요.')
    if len(lines) < 2:
        return answer('few_text', '상품 글자 일부를 읽었어요. 앞면의 제품명과 용량이 함께 들어오도록 각도를 조금 바꾼 뒤 잠시 고정해 주세요.' if not additional else '표시 글자 일부를 읽었어요. 원재료명과 알레르기 문구가 함께 들어오도록 작은 글씨 부분을 카메라에 비춰 주세요.')
    return answer('text_ready', '표시 글자 일부를 읽었어요. 원재료명과 알레르기 표시가 잘리지 않도록 상품을 그대로 고정해 주세요. 촬영하면 표시정보를 확인할게요.' if additional else '상품 글자 일부를 읽었어요. 제품명과 맛, 용량이 함께 들어오도록 상품을 그대로 고정해 주세요. 촬영하면 상품을 확인할게요.', True)
