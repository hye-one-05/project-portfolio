"use strict";

const topics = [
  { name: "산책", words: ["산책", "걷기", "걷는"] },
  { name: "사진", words: ["사진", "카메라"] },
  { name: "독서", words: ["독서", "책", "소설"] },
  { name: "음악", words: ["음악", "노래", "연주"] },
  { name: "요리", words: ["요리", "레시피", "베이킹"] }
];

const letters = [
  { penName: "나뭇잎", text: "산책을 하며 사진을 남겨요. 같은 나무도 계절에 따라 다르게 보여요." },
  { penName: "쉼표", text: "소설을 읽고 음악을 들으며 인상 깊은 구절을 적어 봐요." },
  { penName: "작은 식탁", text: "새로운 레시피로 요리하고, 완성한 접시를 사진으로 남겨요." }
];

function topicsIn(text) {
  const tokens = text.match(/[\p{L}\p{N}]+/gu) || [];
  return topics.filter(topic => topic.words.some(word => tokens.some(token => token.startsWith(word))))
    .map(topic => topic.name);
}

function rankLetters(text) {
  const userTopics = topicsIn(text);
  return letters.map(letter => {
    const candidateTopics = topicsIn(letter.text);
    const shared = userTopics.filter(topic => candidateTopics.includes(topic));
    return { ...letter, shared };
  }).filter(letter => letter.shared.length > 0)
    .sort((first, second) => second.shared.length - first.shared.length);
}

const result = document.querySelector("#result");
document.querySelector("#match-form").addEventListener("submit", event => {
  event.preventDefault();
  const matches = rankLetters(document.querySelector("#letter").value.trim());
  result.replaceChildren();
  if (matches.length === 0) {
    result.textContent = "겹치는 관심사를 찾지 못했습니다. 산책, 사진, 독서, 음악, 요리 중 좋아하는 주제로 써 보세요.";
    return;
  }

  const list = document.createElement("ol");
  matches.forEach(letter => {
    const item = document.createElement("li");
    const title = document.createElement("strong");
    title.textContent = letter.penName + " · " + letter.shared.join(", ");
    const preview = document.createElement("p");
    preview.textContent = letter.text;
    item.append(title, preview);
    list.append(item);
  });
  result.append(list);
});
