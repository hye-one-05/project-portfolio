"""가상 매장의 입장 인원과 결제 방식으로 요금 명세를 출력한다."""

import argparse
from dataclasses import dataclass


ADULT_FEE = 7000
STUDENT_FEE = 5000
ADULT_DISCOUNT = 1000
RESERVATION_DEPOSIT = 5000
PAYMENTS = ("card", "cash", "transfer")


@dataclass(frozen=True)
class Receipt:
    subtotal: int
    discount: int
    deposit: int

    @property
    def due(self) -> int:
        return self.subtotal - self.discount - self.deposit


def calculate(adults: int, students: int, payment: str, reserved: bool) -> Receipt:
    if adults < 0 or students < 0 or adults + students == 0:
        raise ValueError("인원은 0 이상의 정수이고 전체 인원은 1명 이상이어야 합니다.")
    if payment not in PAYMENTS:
        raise ValueError("결제 방식은 card, cash, transfer 중 하나여야 합니다.")
    subtotal = adults * ADULT_FEE + students * STUDENT_FEE
    discount = adults * ADULT_DISCOUNT if payment in ("cash", "transfer") else 0
    deposit = RESERVATION_DEPOSIT if reserved else 0
    return Receipt(subtotal, discount, deposit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adults", type=int, default=0, help="성인 수")
    parser.add_argument("--students", type=int, default=0, help="학생 수")
    parser.add_argument("--payment", choices=PAYMENTS, required=True, help="결제 방식")
    parser.add_argument("--reserved", action="store_true", help="예약금 기납부")
    args = parser.parse_args()
    try:
        receipt = calculate(args.adults, args.students, args.payment, args.reserved)
    except ValueError as error:
        parser.error(str(error))

    print(f"기본 요금    {receipt.subtotal:>8,}원")
    print(f"결제 할인    {receipt.discount:>8,}원")
    print(f"기납부 예약금 {receipt.deposit:>8,}원")
    print(f"현장 결제액  {receipt.due:>8,}원")


if __name__ == "__main__":
    main()
