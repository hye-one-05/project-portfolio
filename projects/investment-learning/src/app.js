"use strict";

const questions = [
  {
    prompt: "가상 종목의 전날 종가는 100점, 오늘 종가는 104점입니다. 종가 변동률은 얼마일까요?",
    options: ["4% 상승", "4% 하락", "104% 상승"],
    answer: 0,
    explanation: "변동률은 (104 − 100) ÷ 100 × 100이므로 4% 상승입니다."
  },
  {
    prompt: "가상 장터에서 첫날 12건, 둘째 날 8건이 거래됐습니다. 두 수치만으로 확인할 수 있는 것은 무엇일까요?",
    options: ["둘째 날 가격이 올랐다", "거래 건수가 4건 줄었다", "둘째 날 거래 금액이 늘었다"],
    answer: 1,
    explanation: "거래 건수는 4건 줄었습니다. 가격이나 거래 금액을 비교하려면 추가 기록이 필요합니다."
  },
  {
    prompt: "가상 공시가 오후 4시에 공개됐습니다. 같은 날 정오 시점에 알 수 있었던 정보만으로 당시 판단을 돌아보려면 어떻게 할까요?",
    options: ["종가를 미리 본다", "오후 4시 공시를 사용한다", "정오까지 공개된 자료만 사용한다"],
    answer: 2,
    explanation: "당시 공개된 자료로 범위를 제한해야 나중에 알게 된 정보가 판단에 섞이지 않습니다."
  }
];

const form = document.querySelector("#answer-form");
const fieldset = document.querySelector("#question");
const options = document.querySelector("#options");
const progress = document.querySelector("#progress");
const feedback = document.querySelector("#feedback");
const check = document.querySelector("#check");
const next = document.querySelector("#next");
const restart = document.querySelector("#restart");
let index = 0;
let score = 0;
let graded = false;

function showQuestion() {
  const question = questions[index];
  graded = false;
  form.hidden = false;
  fieldset.disabled = false;
  check.hidden = false;
  next.hidden = true;
  restart.hidden = true;
  feedback.textContent = "";
  progress.textContent = (index + 1) + " / " + questions.length + " 문항";
  document.querySelector("#prompt").textContent = question.prompt;
  options.replaceChildren();
  question.options.forEach((option, number) => {
    const label = document.createElement("label");
    const radio = document.createElement("input");
    radio.type = "radio";
    radio.name = "choice";
    radio.value = String(number);
    radio.required = true;
    label.append(radio, " " + option);
    options.append(label);
  });
}

form.addEventListener("submit", event => {
  event.preventDefault();
  const choice = form.querySelector("input:checked");
  if (!choice || graded) return;
  const question = questions[index];
  const correct = Number(choice.value) === question.answer;
  graded = true;
  if (correct) score += 1;
  fieldset.disabled = true;
  check.hidden = true;
  feedback.textContent = (correct ? "정답입니다. " : "다시 살펴보세요. ") + question.explanation;
  next.hidden = false;
  next.textContent = index + 1 === questions.length ? "결과 보기" : "다음 문항";
  next.focus();
});

next.addEventListener("click", () => {
  if (!graded) return;
  index += 1;
  if (index < questions.length) {
    showQuestion();
    options.querySelector("input").focus();
    return;
  }
  form.hidden = true;
  next.hidden = true;
  progress.textContent = "퀴즈 완료";
  feedback.textContent = questions.length + "문항 중 " + score + "문항을 맞혔습니다.";
  restart.hidden = false;
  restart.focus();
});

restart.addEventListener("click", () => {
  index = 0;
  score = 0;
  showQuestion();
  options.querySelector("input").focus();
});

showQuestion();
