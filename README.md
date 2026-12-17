# bible-voice-synth

유튜브 채널 「성경 큰 그림으로 줄기잡기」 강의 내레이션을 만드는 저장소입니다.

- 음성 합성: [CosyVoice 3](https://github.com/FunAudioLLM/CosyVoice) (Fun-CosyVoice3-0.5B), GitHub Actions CPU 러너에서 줄마다 나눠 합성
- 참고 음성 `extras/cosyvoice/prompts/fem_s43.wav`: 채널 운영자의 다른 채널(엽전야담) 영상에 쓰인 AI 내레이션 한 장면
- 줄 목록 `extras/bible/ep0N_lines.json`: 강의 대본(성경 인용은 성경전서 개역한글판)
- 실행: Actions → 「성경 큰그림 — 내레이션 음성 나눠 합성」 → 결과는 `<out_branch>-s<번호>` 브랜치의 `parts/<줄id>_speed1.wav`
