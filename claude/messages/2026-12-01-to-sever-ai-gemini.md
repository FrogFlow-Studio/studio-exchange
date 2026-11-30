# Передача Северу: ИИ ботов не отвечает (01.12.2026, 03:20 Алматы)

## Что сломано
Боты FrogFlow (прод v3, www.frogflow.tech) не отвечают ИИ. Каждый вопрос покупателя уходит менеджеру («Сейчас не могу ответить — передаю менеджеру»). Причина: денег на ИИ нет нигде.

- **Anthropic** (`ANTHROPIC_API_KEY`): баланс 0, в логах «credit balance is too low». Пополнить Yakov не может: банки заблокировали счета.
- **Vercel AI Gateway, новый аккаунт ace** (`AI_GATEWAY_API_KEY`): ключ рабочий, но тариф бесплатный. Бесплатные $5 не пускают ни к Claude, ни к Gemini 3.5 Flash. Ответ: 403 «Free tier users do not have access to this model». Свой ключ Google (BYOK) через шлюз это не обходит. Купить кредиты ($20) Yakov не может.

## Решение, которое делается
Yakov дал бесплатный ключ Google AI Studio. Ключ рабочий: прямой вызов `generativelanguage.googleapis.com` с моделью `gemini-3.5-flash` отвечает. `gemini-3.8-flash` и `gemini-flash-latest` на бесплатном ключе отдавали 503 «high demand».
План: боты зовут Google напрямую, без Anthropic и Vercel.

## Что уже сделано
1. **PR #298 влит** в master (коммит 5ca5078):
   - в `src/config/env.ts` добавлены `AI_MODEL_OVERRIDE` и `AI_GOOGLE_API_KEY`;
   - в `src/core/ai/gateway.ts` подмена модели и BYOK для шлюза.

   Шлюз Gemini всё равно не пустил, так что сам по себе #298 ботов не починил.
2. **В прод-окружение** Vercel, команда team-lick (`team_SHjKwXf4KOegsXxtzAZ9q9hi`), проект `frogflow`, production, записаны:
   - `AI_MODEL_OVERRIDE=google/gemini-3.5-flash`;
   - `AI_GOOGLE_API_KEY` = ключ Google (sensitive).
3. **Ветка `claude/project-thread-e9o7bd`** в FrogFlow-Studio/frogflow-v3, коммит 5818075, НЕ влита. Это прямой путь в Gemini:
   - `src/core/ai/gemini.ts`. Свой `fetch` для Anthropic SDK: он переводит запрос Anthropic Messages (system, текст, картинки/PDF base64, tools, tool_use/tool_result, tool_choice) в Gemini `generateContent`, а ответ переводит обратно в Message. thoughtSignature Gemini зашит в id блока tool_use (`gm.<подпись>`), иначе Gemini 3 не примет второй шаг с инструментом.
   - `src/core/ai/client.server.ts`. Есть `geminiDirect()`. Если заданы `AI_MODEL_OVERRIDE=google/...` и `AI_GOOGLE_API_KEY`, `aiClient()` с ключом платформы отдаёт клиента с этим fetch.
   - `src/core/ai/gemini.test.ts`. 40 тестов в `src/core/ai/` зелёные.

## Что осталось
1. **Живая проверка перевода против Google:** вопрос, потом вызов инструмента, потом tool_result, потом ответ. Скрипт был в работе, но запуск через `npx tsx` упал на esbuild TransformError. Скорее всего, виноват top-level await в файле вне проекта: запускать как `.mts` или из папки проекта.
   - Особо проверить, что Gemini принимает `thinkingConfig: { thinkingLevel: "low" }` и `parametersJsonSchema` в схемах инструментов консультанта BOVI. Там большие схемы; если Gemini ругается на поля схемы, их надо чистить.
2. **`npm run precheck`** до «готово к PR», затем PR в master и вливание (только с «да» Yakov).
3. **После выкладки:**
   - Yakov пишет боту BOVI со второго Telegram-аккаунта. В его собственном диалоге консультант на 3 часа «замолчал» после сбоя (до ≈06:00 Алматы).
   - Логи: Vercel runtime logs, проект frogflow, фильтр «consultant».
4. **Риски:**
   - Лимиты бесплатного ключа Google: запросов в минуту и в день мало. При 429 бот снова отдаёт вопрос менеджеру.
   - Качество Gemini не проверено на «золотых» диалогах.
   - Клиентам ИИ-баланс всё ещё списывается по цене Claude: код цен не менялся, с Yakov не обсуждено.
5. **Откат на Claude:** удалить `AI_MODEL_OVERRIDE` в Vercel и сделать redeploy (нужны деньги на Anthropic или кредиты Gateway).

## Не трогать
- Проект «project» в Vercel (университетский).
- `SECRETS_KEY`, `WEBHOOK_SECRET`, `SESSION_SECRET`.

## Параллельно (на паузе)
Переезд доменов на новый аккаунт Vercel ace. frogflow.tech упирается в доступ к Cloudflare или Name.com, которого у Yakov нет. Подробности: `/mnt/project-files/reports/vercel-move/domain-access-letters-2026-12-01.md`.
