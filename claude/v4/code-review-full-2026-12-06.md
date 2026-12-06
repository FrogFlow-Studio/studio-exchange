# FrogFlow: полный разбор кода ветки v4 (06.12.2026)

**Итог: 26 категорий, 178 пунктов.** Метки: хрупко — 84, не готово — 33, лишнее — 24, менять — 21, иначе — 16. В конце — 15 дыр, из-за которых флаг `v4` включит неполный магазин.

Источник — только код. Ветка `v4` репозитория `FrogFlow-Studio/frogflow-v3`, коммит `5d48888`. Для сравнения с продом смотрел `master` (`7b127bb`): прод собирается только из него (`vercel.json`: `"master": true`, `"v4": false`). Планы, статусы, отчёты, `docs/`, память и прошлые разборы не читал. Код не менял, миграции не трогал, флаг не ставил.

Что пройдено: `src/` целиком (2 774 файла `.ts/.tsx`, около 340 тыс. строк без тестов: `core` 104 тыс., `app` 107 тыс., `channels` 33 тыс., `routes` 36 тыс., `v4` 22 тыс.), 77 миграций `migrations/v4` с откатами, 19 миграций `public`, `scripts/v4/*`, `vercel.json`, 14 кронов v3 и 6 кронов v4, тесты (1 118 файлов, около 8 300 `it`), e2e. Достижимость файлов посчитана по графу импортов от маршрутов: 1 699 файлов доходят до прода, 19 зовут только тесты, 3 не зовёт никто.

Опись каждого файла (что делает и где) вынесена в приложение [`code-inventory-2026-12-06.md`](code-inventory-2026-12-06.md): 1 721 файл по 132 папкам. Ниже разбор.

---

## Что сегодня видит живой покупатель

Прод — это `master`. Кода v4 в нём нет вовсе (`git ls-tree origin/master src/` — нет папки `src/v4`).

- Магазин с `served_by = "v2"` обслуживает v3 целиком: бот Telegram (`src/channels/telegram/*`, вход `src/routes/api/telegram.$botId.ts`), Instagram и WhatsApp через Zernio (`src/channels/zernio/*`, вход `src/routes/api/zernio/webhook.ts`), витрина и Mini App (`src/routes/s.$slug.*`), оплаты пяти шлюзов (`src/routes/api/{prodamus,kaspi,stripe,nowpayments,robokassa}*`), 14 кронов из `vercel.json`.
- Ответы ИИ на проде идут через `src/core/ai/client.server.ts` из `master` (шлюз Vercel или Gemini по `AI_MODEL_OVERRIDE`). На ветке v4 этого файла нет: 12 коммитов `master` (#289–#317: Gemini, шлюз ИИ, отдельный и общий Zernio, 429 у Zernio) в `v4` не влиты.
- Магазин с `served_by = "v1"` здесь невидим: Telegram получает 503 и держит обновления для v1.
- Магазин с любым другим значением, в том числе `"v4"`: `master` читает `served_by` только как `v1`/`v2` (`src/core/tenant/directory.ts`, строка 88), всё прочее — «не наш».

## Что включится, если у магазина вручную появится `served_by = "v4"`

**На проде сегодня (`master`) не включится ничего, а выключится всё.** Флаг ставится только руками в базе: операторский API пропускает лишь `v1`/`v2` (`src/routes/api/operator/bots.ts`, `z.enum(["v1","v2"])`), `src/v4/core/served-by.ts` запись `v4` запрещает. Если его всё же поставить:

1. Telegram: вебхук отвечает `200 ok` и **выбрасывает** каждое сообщение (`src/routes/api/telegram.$botId.ts` на `master`, ветка «не v2 и не v1»). Telegram не повторяет, сообщения покупателей теряются навсегда, бот молчит.
2. Instagram/WhatsApp: событие уходит в «аккаунт не привязан ни к одному клиенту v2» (`src/channels/zernio/intake.server.ts`), ответа нет.
3. Оплата: колбэки Prodamus, Kaspi, Stripe, NOWPayments получают `404` (`src/routes/api/*.$botId.ts`). Деньги покупателя списаны, заказ остаётся неоплаченным, шлюз со временем бросает повторы.
4. Витрина и Mini App — «магазин не найден» (`src/core/storefront/access.ts`). Вход продавца в админку — отказ (`src/app/auth/guards.server.ts`, строка 57).
5. Кроны v3 магазин пропускают (`src/routes/api/cron.$job.ts`, фильтр `served_by === "v2"`): рассылки, напоминания, VIP, подписки, продления.

**Если бы в прод выкатили ветку `v4`** (её нигде не собирают, первый запуск был бы сразу живым):

1. Telegram и Zernio уходят в `src/v4/channels/dispatch.server.ts`. Нужно три условия, иначе покупатель не получает ничего: схема `v4` открыта в PostgREST (иначе 503), применены **все** 77 миграций (код зовёт функции из 001–077; отсутствующая функция даёт ошибку, которую код не узнаёт, и вебхук падает с 500), и для магазина вручную выполнен `scripts/v4/copy-from-public.sql` (без строки `v4.shops` первая же запись покупателя падает на внешнем ключе).
2. Покупатель видит **кнопочный магазин без ИИ**: модель жёстко «на стоянке» (`parkedAgentModel` во всех семи местах вызова, `anthropicAgentModel` не вызывается нигде, кроме тестов). Каталог, карточка, оформление нажатиями, заказ, статус по книге (`src/v4/channels/shop-turn.ts`, `shop-hook.ts`, `card.ts`, `checkout-card.ts`).
3. **Фото товаров не открываются**: картинки идут через `/api/img`, а он отдаёт только магазины `v2` (`src/routes/api/img.$botId.$.ts`). Карточка с фото в Telegram не доходит вовсе (`sendPhoto` с битой ссылкой, запасного текста нет — `src/v4/channels/senders.server.ts`).
4. **Ничего не выполняется по расписанию**: крон v4 (`/api/v4/cron/*`) в `vercel.json` не стоит. Нет выдачи купленного (задача `deliver`), уведомлений продавцу, истечения заказов, утренней сводки, добора событий Zernio, пауз воронок.
5. Оплата шлюзом пишется в книгу v4 (`src/v4/channels/gateway.server.ts`). Ссылка оплаты строится из ключей шлюза в настройках v3, но страница настроек v3 для магазина v4 закрыта.
6. Продавец видит меню из 10 страниц v4 (`src/app/admin/nav-model.ts`, `v4AdminNav`); остальные 50 страниц v3 отвечают `err.auth.v4Closed`. Магазин-консультант без продаж (`sells = false`) получает меню v3, где закрыто всё.
7. VIP-бот, публичный API, файлы уроков, «забрать мои данные» для магазина v4 закрыты (проверяют только `v2`).

Подробности и остальные дыры — в категориях ниже и в итоговом списке в конце.

---

## 1. Флаг `served_by` и переключение магазина

1. **хрупко** — `master` не знает значения `v4`: поставленный руками флаг на проде глушит бота, оплаты и витрину (см. выше). Защиты от этого нет нигде, кроме привычки. — `src/core/tenant/directory.ts` (master), `src/routes/api/telegram.$botId.ts` (master)
2. **хрупко** — на `master` Telegram-вебхук для «не v1 и не v2» отвечает 200 и теряет обновление. Для любого опечатанного значения флага это тихая потеря сообщений. — `src/routes/api/telegram.$botId.ts`
3. **не готово** — кнопки переезда нет: `v4MoveFn` возвращает `transfer: "off"`, `canCutOver`/`servedByAfter` ни один маршрут не зовёт. — `src/app/operator/v4-desk.functions.ts`, `src/v4/transfer/cutover.ts`
4. **иначе** — переезд разложен на три ручных шага в трёх местах: SQL-скрипт вне миграций (`scripts/v4/copy-from-public.sql`), код переноса ИИ-продавца, недоступный из прода (`src/v4/transfer/*`), и правка флага в базе. Единой операции с отчётом и откатом нет.
5. **хрупко** — откат с v4 назад на v2 описан в коде одной строкой («обратный флаг, строки назад руками не переносятся»): заказы, оплаты и покупатели, появившиеся на v4, v3 не увидит. — `src/v4/transfer/cutover.ts`
6. **лишнее** — `WRITABLE_SERVED_BY` и `servedByWritable` нигде не используются: запрет записи `v4` держится на zod в операторском API, а не на этой функции. — `src/v4/core/served-by.ts`
7. **хрупко** — `payLane` сводит всё, что не `v2`/`v4`, в `other`, а маршруты потом отдельно сравнивают с `"v2"`: две разные проверки одного флага в каждом вебхуке. — `src/v4/core/served-by.ts`, `src/routes/api/*.$botId.ts`
8. **менять** — проверка «только v2» повторена руками в каждом маршруте (`img`, `takeout`, `v1.$`, `telegram.$botId.vip`, `course-file`, `health`, крон). Новая точка входа для v4 должна помнить каждый из них. Нужна одна функция «какая платформа отвечает за этот вход». — `src/routes/api/*`

## 2. Вебхук Telegram для магазина v4

1. **хрупко** — ошибка «нет функции» (миграция не применена) не распознаётся: `SCHEMA = /schema must be one of|PGRST106/` ловит только закрытую схему. Остальное — 500, Telegram повторяет, покупатель молчит. — `src/v4/channels/dispatch.server.ts`
2. **хрупко** — нет строки `v4.shops` (не запускали перенос) — внешний ключ падает на первой записи покупателя, тот же 500 и тишина. — `src/v4/channels/shop-hook.ts` (`touchBuyer`), `migrations/v4/002-money.sql`
3. **хрупко** — список чатов продавца читается с `catch → []`: при сбое чтения продавец становится покупателем и получает каталог в чате уведомлений. — `src/v4/channels/dispatch.server.ts` (`sellerChats`)
4. **хрупко** — ветка продавца не отмечает `update_id`: повтор Telegram даёт продавцу вторую подсказку, а при живой модели — второй вызов помощника. — `src/v4/channels/dispatch.server.ts`
5. **хрупко** — запасной ответ после `adaptTelegram` всегда на русском: `outboundOf(result, chat, "ru", shop)`. — `src/v4/channels/dispatch.server.ts`
6. **хрупко** — `/start <метка>` превращается в `{kind: "start"}` без метки: источники (`src_…`) у магазина v4 теряются. — `src/v4/channels/shop-hook.ts` (`telegramShopEvent`)
7. **не готово** — оплата Telegram Stars (`pre_checkout_query`, `successful_payment`) в v4 не разбирается: покупатель, нажавший оплату звёздами, получит тайм-аут. — `src/v4/channels/shop-hook.ts`, `dispatch.server.ts`
8. **хрупко** — продавец, который пишет боту из своего же чата как покупатель (проверка покупки), всегда попадает в ветку продавца: проверить свой магазин глазами покупателя с этого аккаунта нельзя. — `src/v4/channels/dispatch.server.ts`
9. **иначе** — ответ продавца покупателю — строкой `reply:<uuid дела> текст`, uuid нужно перепечатать руками. В v3 продавец отвечает ответом на сообщение. — `src/v4/channels/seller-chat.ts`
10. **хрупко** — вебхук Telegram на v4 обрабатывает ход синхронно, без фона и без лимита частоты от покупателя (у v3 есть `telegramInboundAllowed`). — `src/routes/api/telegram.$botId.ts`
11. **не готово** — VIP-бот магазина v4 мёртв: его вебхук пускает только `v2`, а в v4 нет ни тарифов, ни чеков VIP-бота, только счётчик людей. — `src/routes/api/telegram.$botId.vip.ts`, `src/v4/channels/vip.ts`

## 3. Instagram и WhatsApp (Zernio) для магазина v4

1. **хрупко** — событие только ставится в очередь, ход — в фоне; если фон умер, событие ждёт крона `jobs`, которого нет в расписании. Покупатель не получит ответа никогда. — `src/v4/channels/zernio-queue.ts`, `vercel.json`
2. **не готово** — comment-to-DM v4: таблицу `v4.comment_rules` не пишет никто (ни миграция, ни код, ни перенос), а отправку `runCommentSends` не зовёт ни крон, ни маршрут. Комментарии записываются и лежат. — `src/v4/channels/comments.ts`, `migrations/v4/006-comments.sql`
3. **не готово** — добор пропущенных вебхуков (как `inbox-poll` у v3) для v4 не сделан: v3-крон берёт только `v2`. — `src/routes/api/cron.$job.ts`
4. **хрупко** — Zernio-ветка v4 строится на клиенте `src/channels/zernio/api.server.ts` с ветки v4, где нет обработки 429 из `master` (#307, #317). При общем ключе 60 запросов в минуту ответы будут теряться. — `src/channels/zernio/api.server.ts`
5. **хрупко** — запасной аккаунт для отправки — «единственный аккаунт площадки»; при двух аккаунтах Instagram у магазина сообщения покупателю без записанного аккаунта не уходят (`failed`). — `src/v4/channels/senders.server.ts` (`soleZernioAccount`)
6. **хрупко** — фото чека из Direct качается по ссылке Zernio без проверки типа содержимого; ограничен только размер. — `src/v4/channels/dispatch.server.ts` (`fetchPhoto`)
7. **хрупко** — пауза бота, когда продавец ответил руками, держится на поле `sentVia`: нет поля — «не человек», и бот продолжит отвечать поверх продавца. — `src/v4/channels/shop-hook.ts` (`zernioSellerEvent`)
8. **хрупко** — кнопки в Zernio режутся до трёх (`slice(0, 3)`), кнопки Mini App выбрасываются молча; покупатель Instagram не увидит часть выбора. — `src/v4/channels/dispatch.server.ts`

## 4. Кнопочный магазин v4 в чате (карточка, оформление, заказ)

1. **хрупко** — все кнопки карточки в одной строке клавиатуры Telegram (`inline_keyboard: [buttons]`): при 4–6 кнопках подписи обрезаются. — `src/v4/channels/senders.server.ts`
2. **хрупко** — карточка с фото при ошибке `sendPhoto` не уходит текстом: `failed`, покупатель ничего не видит. С битыми картинками (раздел «Витрина») это каждый товар с фото. — `src/v4/channels/senders.server.ts`
3. **хрупко** — язык по умолчанию везде `"ru"`, а не язык магазина (`v4.shops.default_lang` есть). У магазина в Кыргызстане или Узбекистане первая карточка — по-русски. — `src/v4/channels/card.ts`, `checkout-card.ts`, `funnel.ts`, `funnel-start.ts`, `funnel-wait.ts`
4. **хрупко** — `shop-turn.ts` (1 154 строки) — один файл на весь путь покупателя: каталог, поиск, карточка, оформление, оплата, отмена, чек, повтор заказа. Любая правка задевает всё. — `src/v4/channels/shop-turn.ts`
5. **хрупко** — согласие с офертой: при сбое чтения настроек считается «не нужно» (`catch → {offer:false, privacy:false}`), покупатель оформляет без согласия. — `src/v4/channels/shop-config.server.ts`
6. **хрупко** — физический товар распознаётся по флагу `physical` (его ставит триггер по `track_stock`); перенос `copy-from-public.sql` не копирует ни `track_stock`, ни `physical`, и физические товары после переноса идут как цифровые (без адреса и шагов доставки). — `migrations/v4/035-compass.sql`, `scripts/v4/copy-from-public.sql`
7. **иначе** — вид товара в базе — только `file` или `club` (`check` в 002), физический товар — это «файл с флагом». Цветы, 3D-печать, услуги так не выражаются. — `migrations/v4/002-money.sql`, `024-platform.sql` (`save_product`)
8. **не готово** — мультивалюта: цены в другой валюте берутся из `v4.product_prices` и курса `v4.fx_rates`. `fx_rates` не пишет никто, `product_prices` — только скрипт переноса. Покупатель из другой страны получает «товар недоступен». — `migrations/v4/002-money.sql`
9. **хрупко** — свободный текст заказом не становится и без модели отвечает словарём (`words.ts`, 194 строки, 4 языка): всё, что вне словаря, остаётся без ответа. — `src/v4/channels/words.ts`, `shop-turn.ts`
10. **хрупко** — память карточки пишется условно по `rev`; проигравшая запись карточку не шлёт и ничего не говорит покупателю (`lost: true`). Двойное нажатие в быстрой сети даёт молчание вместо второй карточки. — `src/v4/channels/shop-hook.ts`
11. **иначе** — ответа «некуда отправить» (у Zernio нет переписки) покупатель не получает, продавцу открывается дело. Правильно, но одно дело на покупателя (`noaddr:<buyer>`) — второе такое событие уже не видно. — `src/v4/channels/shop-hook.ts`
12. **не готово** — подписи «Купить», «Оплатить», «Отменить» и прочие есть только в 4 языках; `ky` (кыргызский), который в v3 по желанию, в v4 не предусмотрен. — `src/v4/channels/card.ts`, `checkout-card.ts`

## 5. Витрина сайта и Mini App для магазина v4

1. **хрупко** — витрина открыта для v4 (`storefrontOpen`), а картинки `/api/img` — только для `v2`: на сайте и в Mini App все фото — 404. — `src/core/storefront/access.ts`, `src/routes/api/img.$botId.$.ts`
2. **хрупко** — витрина показывает каталог v3 (`public.products`), а заказ пишет в v4 по тем же id. Товар, добавленный продавцом в панели v4, на витрине не появится; товар v3 не в тенге в v4 не переносится — заказ «не удался». — `src/core/storefront/web-place.ts`, `scripts/v4/copy-from-public.sql`
3. **хрупко** — вариант товара теряется: `cartProductIds` берёт `product_id` и выбрасывает `product_variant_id`. Товар с вариантами на v4 — отказ `choose_variant` и «заказ не удался». — `src/core/storefront/web-place.ts`
4. **не готово** — промокод, подарочный сертификат, «это подарок» и подарочная упаковка в пути v4 не передаются: `placeOnV4` их не принимает. — `src/core/storefront/web-place.ts`
5. **не готово** — подарочные сертификаты на сайте для v4 закрыты (`legacySalesOpen`), своих в v4 нет (сертификат в `src/v4/seller/friday.ts` доступен только тестам). — `src/app/storefront/gift.functions.ts`
6. **хрупко** — страница курса читает курсы v3, а доступ после оплаты появляется в v4; файлы уроков (`/api/course-file`) пускают только `v2`. Купивший курс на v4 его не откроет. — `src/routes/s.$slug.course.$itemId.tsx`, `src/app/storefront/course-file.server.ts`
7. **менять** — витрина (ядро v3) импортирует модуль панели `@/app/admin/v4-today.server` ради `v4DbOf`: ядро зависит от админки. — `src/core/storefront/web-place.ts`

## 6. Деньги v4: книга, заказы, шлюзы

1. **хрупко** — Robokassa: валюта платежа берётся **из заказа**, а не из уведомления; проверка «валюта не совпала» для Robokassa поэтому никогда не срабатывает. — `src/v4/channels/gateway.server.ts` (`readRobokassa`)
2. **хрупко** — Prodamus в v4 не разбирает валюту карты, как v3 (`prodamusCardCurrency`, `prodamusSumNote`): оплата картой РФ в форме в тенге и списание «не столько, сколько выставили» в книге v4 неотличимы от обычной оплаты. — `src/v4/channels/gateway.server.ts` (`readProdamus`), `gateway-facts.ts`
3. **хрупко** — Kaspi без валюты в уведомлении считается `KZT` по умолчанию. — `src/v4/channels/gateway-facts.ts`
4. **хрупко** — оплата чужого или несуществующего заказа открывает дело `payment_on_closed` — «оплата по закрытому», хотя заказа нет; продавец увидит не то. — `src/v4/channels/gateway.server.ts` (`reportUnapplied`)
5. **не готово** — ключи шлюзов магазин v4 берёт из настроек v3 (`prodamusFor(ctx)` и т. п.), а страница настроек v3 для него закрыта: сменить ключ продавец не может. — `src/v4/channels/pay-link.server.ts`, `src/app/auth/guards.server.ts`
6. **не готово** — способы оплаты v4: скрипт переноса копирует только «перевод», автооплаты «подключает оператор отдельно» — кода для этого нет. — `scripts/v4/copy-from-public.sql`
7. **лишнее** — `createOrder`, `closeOrder`, `expireOrders`, `recordChargeback` экспортированы, но в проде не вызываются: заказы создаёт `place_order`, истекает их `tick`. — `src/v4/core/money/money.ts`
8. **хрупко** — гонки книги (`for update`) на PGlite не проверить (одно подключение); проверка — ручной `scripts/v4/race-check.sh` на отдельном Postgres, в `check`/`gate` её нет. — `scripts/v4/race-check.sh`
9. **не готово** — возврат через шлюз (у v3 `provider-refund.server.ts`) в v4 не сделан: возврат — только запись в книге, денег шлюз не вернёт. — `src/v4/core/money/money.ts`

## 7. Выдача, доступы, кабинет, школа v4

1. **не готово** — задачу `deliver` (ссылка в кабинет после оплаты) выполняет крон `jobs`, которого нет в расписании: оплаченный цифровой заказ на v4 не выдаётся. — `src/v4/jobs/deliver.ts`, `vercel.json`
2. **не готово** — файлы товаров (`v4.product_files`) пишет только скрипт переноса; загрузки файла к товару в панели v4 нет. Новый цифровой товар продаётся без файла. — `migrations/v4/009-product-files.sql`, `src/app/admin/v4-product-desk.tsx`
3. **не готово** — уроки: `addLesson`, `completeLesson`, `studentLessons` в проде не вызываются; уроки v3 в v4 не переносятся. — `src/v4/core/platform.ts`, `src/v4/seller/streams.ts`
4. **не готово** — закрытый чат клуба (068): приглашение одноразовой ссылкой работает только через крон `jobs`. — `src/v4/jobs/club-chat.ts`
5. **хрупко** — `club-chat.ts` глушит ошибки Telegram (`catch {}`, `.catch(() => undefined)`) в четырёх местах: не выгнанный из клуба после конца доступа останется незамеченным. — `src/v4/jobs/club-chat.ts`
6. **лишнее** — `revokeAccess`, `cabinetItems`, `vipActiveAccess` экспортированы, в проде не вызываются. — `src/v4/core/access/access.ts`, `src/v4/core/platform.ts`
7. **хрупко** — кабинет покупателя (`/api/c/...`) работает по токену в адресе; срок и отзыв ссылки решает SQL, но ссылка уходит в чат и может пересылаться. — `src/routes/api/c.$botId.$token.$fileId.ts`, `src/v4/cabinet/cabinet.ts`

## 8. Кроны и фоновые задачи v4

1. **не готово** — шесть кронов v4 (`tick`, `jobs`, `notify-now`, `notify-digest`, `vip-count`, `morning`) не стоят в `vercel.json`. Без них v4 — магазин без времени. — `vercel.json`, `src/routes/api/v4.cron.$job.ts`
2. **хрупко** — `shops: () => Promise.all(tenants.map(shopOf))`: сбой настроек одного магазина валит весь проход для всех магазинов v4. — `src/app/v4/cron.server.ts`
3. **хрупко** — крон v4 не ведёт журнал запусков и не продолжает с места (у v3 есть `recordCronRun`, `cronBudget`, `readCronResume`); оператор не увидит, что он молчит. — `src/routes/api/v4.cron.$job.ts`
4. **хрупко** — `v4.tick` переопределён трижды (003, 004, 027), всего 38 из 304 функций v4 переписаны в поздних миграциях целиком. Пропуск одной миграции молча возвращает старое поведение. — `migrations/v4/*.sql`
5. **иначе** — кроны v3 и v4 разделены по флагу, но для v4 не повторены: `ensure-webhook`, аватар бота, быстрые вопросы Instagram, продления подписки платформы, наблюдатель, здоровье каналов. — `src/routes/api/cron.$job.ts`
6. **хрупко** — `morning.ts` при исключении отправки пишет `unknown`; сводка за день не повторится, но и продавец не узнает, что её не было. — `src/v4/jobs/morning.ts`

## 9. ИИ-продавец v4 (agent)

1. **не готово** — модель на стоянке везде: `parkedAgentModel` в `dispatch.server.ts`, `v4-seller.server.ts`, `v4-lost.server.ts`, `v4-assistant.server.ts`, `v4-texts.server.ts`, `operator/v4-assistant.server.ts`. `anthropicAgentModel` из прода не вызывается. — `src/v4/agent/model.ts`, `anthropic.server.ts`
2. **не готово** — голосовые: `speech.server.ts` доходит только до тестов; покупатель v4 с голосовым получает «напишите текстом». — `src/v4/agent/speech.server.ts`
3. **не готово** — флажки `AI_GATES` (`live_exam`, `shadow`, `night_review`) и `gateOpen` в проде не используются: шагов включения нет. — `src/v4/agent/gates.ts`
4. **менять** — модель v4 создаёт свой `new Anthropic(...)` мимо общего клиента ИИ, который на `master` уже переключает шлюз и Gemini (`src/core/ai/client.server.ts`). После слияния v4 обойдёт этот переключатель. — `src/v4/agent/anthropic.server.ts`
5. **хрупко** — цена вызова считается функцией из v3-консультанта (`callUsd` в `src/core/consultant/engine.server.ts`, 2 130 строк) по регулярке: `sonnet-5-5` оплачивается как `sonnet-5`, любая новая модель молча получает цену соседней. — `src/v4/agent/anthropic.server.ts`, `src/core/consultant/engine.server.ts` (`modelPrice`)
6. **хрупко** — у клиента Anthropic нет своего тайм-аута, только `signal` вызывающего. Вызов без сигнала будет висеть до предела функции. — `src/v4/agent/anthropic.server.ts`
7. **лишнее** — `blockBuyer`, `unblockBuyer`, `forgetBuyer`, `aiValueReport` (обезличивание по просьбе, «стоил/принёс») экспортированы и в проде не вызываются. — `src/v4/agent/conversation.ts`
8. **лишнее** — `findProductsWide`, `catalogSearchMode`, `listExamCandidates`, `acceptExamCandidate`, `readWalletDrift` — без вызова в проде. — `src/v4/core/depth.ts`
9. **иначе** — три движка ИИ-ответа покупателю рядом: консультант v3 (`src/core/consultant/engine.server.ts`, 2 130 строк), консультант по прайсу (`src/core/consultant/pricelist/engine.server.ts`, 999), ядро v4 (`src/v4/agent/run.ts`, 742). Цена, кошелёк, проверка ответа у каждого свои.
10. **хрупко** — две модели: `AGENT_MODEL = "claude-sonnet-5"`, `FAST_AGENT_MODEL = "claude-haiku-5-5"`; выбор «простого» по словам (`route.ts`) на 4 языках. — `src/v4/agent/anthropic.server.ts`, `route.ts`

## 10. ИИ-помощник продавца и оператора v4 (assistant)

1. **не готово** — помощник в чате продавца и в панели всегда отвечает «на стоянке» и показывает прежнюю подсказку. — `src/v4/channels/dispatch.server.ts` (`sellerAssistant`), `src/app/admin/v4-assistant.server.ts`
2. **менять** — `actions.ts` — 2 173 строки и 73 действия в одном файле. — `src/v4/assistant/actions.ts`
3. **хрупко** — «Да»/«Нет» в Telegram — кнопки `v4a:yes`/`v4a:no` без ссылки на конкретное предложение: старая кнопка из истории подтвердит последнее предложение. — `src/v4/channels/dispatch.server.ts`
4. **хрупко** — роль «владелец» в Telegram определяется сравнением `ownerTelegramId === chat`; другой чат уведомлений — «менеджер». Групповой чат уведомлений, где пишет сам владелец, даёт ему права менеджера. — `src/v4/channels/dispatch.server.ts`
5. **не готово** — помощник оператора (`assistant/operator.ts`) подключён к странице, но модель та же припаркованная. — `src/v4/assistant/operator.ts`, `src/app/operator/v4-assistant.server.ts`

## 11. Панель продавца v4

1. **не готово** — у магазина v4 нет страницы настроек: Telegram-токен, команда, Instagram/WhatsApp, зоны доставки, юр. документы, ключи шлюзов живут в настройках v3, а они закрыты (`err.auth.v4Closed`). — `src/app/admin/nav-model.ts`, `src/app/auth/guards.server.ts`
2. **хрупко** — магазин-консультант (`sells = false`) или «рабочее место консультанта» на v4 получает меню v3, где каждая страница отвечает отказом. — `src/app/admin/nav-model.ts` (строка 160)
3. **не готово** — на «Сегодня (v4)» работают 4 действия (`receipt_accept`, `receipt_reject`, `return_to_bot`, `close_case`); «ответить покупателю», «способы оплаты», «открыть заказ» код сам называет будущими. — `src/v4/screens/actions.ts`
4. **лишнее** — `v4-friday.functions.ts`, `v4-milestone.functions.ts`, `v4-wednesday.functions.ts` не импортирует никто: серверные функции без страницы. Вместе с ними только тестам нужны `seller/friday.ts`, `seller/chat-invoice.ts`, `seller/day-summary.ts`. — `src/app/admin/`, `src/v4/seller/`
5. **не готово** — рассылки, розыгрыши, площадка: `enqueueBroadcast`, `enterGiveaway`, `setMarketListing`, `marketProducts` в проде не вызываются. — `src/v4/core/platform.ts`
6. **не готово** — баллы лояльности в v4 — две противоречащих системы: перенос пишет `v4.points` («после переезда баллы ведёт только v4»), а `addLoyaltyPoints` прибавляет в `public.bot_users.loyalty_points`. Вторая доходит только до тестов. — `scripts/v4/copy-from-public.sql`, `src/v4/seller/milestone.ts`
7. **лишнее** — `school-stock.ts`: 8 из экспортов (`flowerCard`, `partialOrderCard`, `zoneButton`, `revenueText`, `staleText` и др.) в проде не используются. — `src/v4/screens/school-stock.ts`
8. **лишнее** — `talk-filters.ts`: `waitingTalks`, `mineTalks`, `needsRemindConfirm`, `staffDesk` — только тесты; роли `curator`/`warehouse` из `staffDesk` в ролях админки нет. — `src/v4/screens/talk-filters.ts`
9. **менять** — `panel-texts.ts` — 1 141 строка строк на 4 языках в одном объекте. — `src/v4/screens/panel-texts.ts`
10. **хрупко** — `v4-product-desk.tsx` (822 строки) создаёт только `file`/`club`; физический товар, вариант, цена в другой валюте, фото, файл — из панели не задать. — `src/app/admin/v4-product-desk.tsx`, `src/v4/core/platform.ts` (`saveProduct`)
11. **хрупко** — «Почему не купили», перевод карточки, проверка анкеты ИИ — кнопки есть, ответ всегда «модель выключена». — `src/app/admin/v4-lost.server.ts`, `v4-texts.server.ts`, `v4-seller.server.ts`
12. **хрупко** — выгрузка v4 (`/api/admin/v4-export`) берёт базу через `v4DbOf` модуля «Сегодня»: чужая зависимость ради одной функции. — `src/routes/api/admin/v4-export.$kind.ts`

## 12. Пульт оператора v4

1. **не готово** — «Переезд» — заглушка с текстом `MOVE_OFF`. — `src/routes/operator._authed.v4-move.tsx`, `src/app/operator/v4-desk.functions.ts`
2. **хрупко** — «Глазами продавца» (`v4LookFn`) принимает `servedBy` от браузера оператора, а не из базы. — `src/app/operator/v4-desk.functions.ts`
3. **лишнее** — `admitV4Shop`, `claimOperatorDigest`, `cutoverDecision` экспортированы и не вызываются. — `src/v4/screens/console.ts`, `src/v4/core/platform.ts`
4. **хрупко** — стол оператора суммирует выручку и счёт платформы только в KZT, остальные валюты лежат отдельно и в итог не входят. — `src/v4/screens/operator-desk.ts`

## 13. Перенос магазина v3 → v4

1. **хрупко** — `copy-from-public.sql` переносит **только товары в тенге**; база магазина всегда `KZT`. Магазин в сомах или рублях получает пустой каталог (в отчёте — `products_not_kzt`). — `scripts/v4/copy-from-public.sql`
2. **иначе** — в скрипте зашит конкретный клиент: «у Копилки все товары KZT». — `scripts/v4/copy-from-public.sql`
3. **не готово** — скрипт не переносит описания, фото, ключевые слова, категории, остатки, уроки, тесты, промокоды, скидки, зоны доставки, автооплаты. Описания и фото должен был добавить `transfer_from_v3`, но его код (`src/v4/transfer/*`) из прода не вызывается. — `scripts/v4/copy-from-public.sql`, `src/v4/transfer/apply.ts`
4. **хрупко** — скрипт написан «после миграций 001–009»; колонки 010–077 (`physical`, `photo_paths`, `keywords`, `default_lang`, …) он не заполняет. — `scripts/v4/copy-from-public.sql`
5. **не готово** — «вторая опись» (`shop-carry.ts`: склад, VIP, промокоды) и `read-v3.server.ts` доходят только до тестов. — `src/v4/transfer/shop-carry.ts`, `read-v3.server.ts`
6. **хрупко** — открытые заказы v3 не переносятся («закрыть в v3 до переезда»), а флаг закрывает v3-вебхуки шлюзов: оплата открытого заказа v3 после переезда уйдёт в книгу v4 и там не найдётся. — `scripts/v4/copy-from-public.sql`, `src/routes/api/*.$botId.ts`
7. **хрупко** — VIP-подписчики переносятся, а VIP-бот на v4 не работает (п. 2.11): продлить подписку некуда. — `scripts/v4/copy-from-public.sql`
8. **хрупко** — README называет `transfer_catalog` записью каталога; в коде это чтение активных товаров v4. Текст обещает больше кода. — `src/v4/README.md`, `migrations/v4/022-transfer-from-v3.sql`
9. **иначе** — перенос живёт в `scripts/` вне миграций и вне кода, `create or replace function` в схеме `v4` руками в день переезда; версия функции в базе не отслеживается. — `scripts/v4/copy-from-public.sql`

## 14. Схема и миграции v4

1. **хрупко** — код зовёт функции из всех 77 миграций; частично применённая схема даёт 500 вместо понятного «не подключено» (см. 2.1). Проверки «схема той же версии, что код» нет. — `src/v4/core/db.ts`
2. **менять** — `V4_JSON_FUNCTIONS` — ручной список функций, которые возвращают jsonb. Забыли добавить — PostgREST-чтение молча даёт пусто; в тестах (PGlite) этого не видно. — `src/v4/core/db.ts`
3. **хрупко** — e2e v4 гоняются на PGlite (`tests/e2e/pg-stub.ts`), не через PostgREST: разница в форме ответа, правах `tenant_bot` и открытии схемы проверяется только списком выше. — `tests/e2e/pg-stub.ts`, `src/v4/test/pg.ts`
4. **хрупко** — 38 функций переопределены в поздних миграциях целиком; откат `.down.sql` поздней миграции должен вернуть текст ранней — ошибка там вернёт не ту версию. — `migrations/v4/*.down.sql`
5. **менять** — `db-types.ts` (3 822 строки) не знает схемы `v4`; весь доступ к v4 идёт через `as unknown as RpcClient` (53 таких приведения в `src/`). — `src/core/db-types.ts`, `src/v4/core/db.ts`
6. **хрупко** — `copy-from-public.sql` и все миграции применяются руками в SQL-редакторе; таблицы версий применённых миграций нет. — `migrations/v4/`, `scripts/v4/`
7. **иначе** — миграции `public` (19-x … 25-1, 19 файлов) меняют схему, хотя правило проекта «схема базы не меняется»; часть кода (`market/buyer.functions.ts`: «таблицы нет — блок «скоро»») живёт с проверкой «а есть ли таблица». — `migrations/`, `src/app/market/buyer.functions.ts`

## 15. v3: деньги и оплаты

1. **хрупко** — Prodamus засчитывает оплату суммой «к оплате» (`expected`), а не суммой платежа: недоплата помечается заметкой, но заказ становится оплаченным. — `src/routes/api/prodamus.$botId.ts`
2. **хрупко** — события `order.payment` (журнал оплат с суммой и номером) лежат в `zernio_logs` со статусом `event`; чистка удаляет такие строки старше 180 дней, исключения есть для `order.refund`, но не для `order.payment`. Возврат через шлюз читает именно их (`provider-refund.server.ts`) и через полгода не найдёт оплату. — `src/core/retention/retention.ts`, `src/app/payments/provider-refund.server.ts`, `src/core/export/payments.ts`
3. **иначе** — `zernio_logs` (журнал вебхука) служит общей таблицей учёта: оплаты, возвраты, склад, розыгрыши, диалоги, жалобы. Чистка держится на списке исключений из 10 видов; каждый новый вид учёта, не вписанный туда, удалится через 30/180 дней. — `src/core/retention/retention.ts`
4. **хрупко** — обход подписок читает открытые счета `limit(20)` и отфильтровывает пополнения ИИ; при 20+ открытых пополнениях счёт за тариф выставится второй раз. — `src/app/operator/subscription-sweep.server.ts`
5. **хрупко** — `plans.server.ts` и `ai-topup.server.ts` выбирают последние 20 отправленных счетов (`limit(20)`) — без постраничного чтения. — `src/app/operator/plans.server.ts`, `ai-topup.server.ts`
6. **менять** — пять маршрутов шлюзов повторяют одну схему (подпись → заказ → сумма → «оплачено» → выдача → журнал), каждый в своём файле с отличиями в мелочах. — `src/routes/api/{prodamus,kaspi,stripe,nowpayments,robokassa}*.ts`
7. **хрупко** — после «оплачено» выдача идёт в `runInBackground` с `catch → console.error`: сбой выдачи после оплаты виден только в логе. — `src/routes/api/prodamus.$botId.ts`

## 16. v3: Telegram

1. **менять** — `copy.ts` — 2 239 строк текстов бота в одном файле. — `src/channels/telegram/copy.ts`
2. **лишнее** — `legacy.ts` (кнопки v1 в старых чатах) и вся ветка `served_by = "v1"` в вебхуках нужны только пока есть клиенты на v1. — `src/channels/telegram/legacy.ts`
3. **хрупко** — «медленные» обновления (чек, подтверждение, фото) уходят в фон после ответа 200; если фон не доживёт, Telegram уже не повторит, а покупатель не узнает. — `src/routes/api/telegram.$botId.ts`
4. **менять** — `courses.ts` (951 строка) и `jobs.ts` (744) — сценарии школы и все фоновые задачи канала в одном файле каждый. — `src/channels/telegram/courses.ts`, `jobs.ts`
5. **иначе** — продажа в чате Telegram (`src/channels/telegram/update/*`), в Direct/WhatsApp (`src/channels/zernio/shop/*`) и в v4 (`src/v4/channels/shop-turn.ts`) — три реализации одного магазина с разными шагами оформления.

## 17. v3: Instagram и WhatsApp (Zernio)

1. **хрупко** — на ветке `v4` нет обработки 429 Zernio из `master` (#307, #317): при слиянии в любую сторону будет конфликт в `api.server.ts`, `automations.server.ts`, `handle-message.ts`. — `src/channels/zernio/*`
2. **хрупко** — добор зависших событий читает `limit(50)` без сортировки и пропускает ещё не брошенные: 50 свежих «в работе» строк навсегда закрывают дорогу остальным. — `src/channels/zernio/dispatch.server.ts`
3. **менять** — пять файлов больше 1 000 строк: `two-step.server.ts` (1 693), `shop/route.server.ts` (1 609), `handle-message.ts` (1 442), `automations.server.ts` (1 434), `shop/checkout.server.ts` (1 228). — `src/channels/zernio/`
4. **иначе** — модули названы по дню чужого среза: `shop/evening.server.ts` и `evening-copy.ts` («вечерний срез AATeach 11.10»), `pay-trouble.server.ts` («дневной срез AATeach 12.10»). Правило по клиенту, а не по поведению. — `src/channels/zernio/shop/`
5. **хрупко** — опрос ящика `inbox-poll` раз в минуту по всем клиентам и консультант делят один ключ Zernio (60 запросов в минуту). — `src/routes/api/cron.$job.ts`, `src/channels/zernio/inbox-poll.server.ts`

## 18. v3: ИИ

1. **менять** — модели заданы в 12 константах по файлам (`DEFAULT_MODEL`, `POSTPAY_MODEL`, `OBSERVER_MODEL`, `TRIAGE_MODEL`, `COUNTRY_AI_MODEL`, `TUTOR_MODEL`, `RECEIPT_AI_MODEL`, `SMART_SEARCH_MODEL`, `LEAD_SCORE_MODEL`, `PRICELIST_MODELS`, `AGENT_MODEL`, `FAST_AGENT_MODEL`); старая `claude-haiku-4-5` ещё в поиске и лидах. — `src/core/*/…`, `src/v4/agent/anthropic.server.ts`
2. **менять** — на ветке `v4` 14 файлов создают `new Anthropic(...)` сами; на `master` часть уже переведена на `src/core/ai/client.server.ts`. — `src/core/consultant/engine.server.ts`, `src/core/search/smart.server.ts` и др.
3. **менять** — `engine.server.ts` консультанта — 2 130 строк: промпт, инструменты, цены моделей, кошелёк, проверка ответа. Цены моделей (`modelPrice`) отсюда же берёт v4. — `src/core/consultant/engine.server.ts`
4. **лишнее** — `pricelist/eval/*` (прогон экзамена консультанта по прайсу) доходит только до тестов. — `src/core/consultant/pricelist/eval/`
5. **хрупко** — цены моделей по регулярке (`/sonnet-5/`, `/haiku-5/`) — новая модель с похожим именем молча получит чужую цену, а с непохожим — цену по умолчанию. — `src/core/consultant/engine.server.ts`

## 19. v3: кроны

1. **иначе** — крон `health` (раз в 15 минут) несёт шесть разных задач (`digest`, `health`, `morning`, `pricelist`, `weekly`, `zernio`) в одном бюджете времени. — `src/routes/api/cron.$job.ts`
2. **менять** — `cron.$job.ts` (538 строк) — все 14 кронов одним `switch`. — `src/routes/api/cron.$job.ts`
3. **хрупко** — два крона каждую минуту (`broadcast`, `inbox-poll`) обходят всех клиентов: время прохода растёт с числом клиентов, следующий запуск может начаться до конца предыдущего. — `vercel.json`

## 20. v3: витрина, площадка, главная

1. **не готово** — площадка: «Избранное» и общий вход помечены «скоро заработает» в текстах для покупателя. — `src/app/market/i18n.ts`, `favorite-i18n.ts`, `buyer.functions.ts`
2. **менять** — `storefront.ts` — 2 465 строк текстов витрины в одном файле. — `src/app/i18n/storefront.ts`
3. **менять** — `s.$slug.p.$id.tsx` (845 строк), `catalog-view.tsx` (815) — страницы витрины с логикой внутри компонента. — `src/routes/s.$slug.p.$id.tsx`, `src/app/storefront/catalog-view.tsx`

## 21. v3: админка и пульт оператора

1. **хрупко** — название клиента в интерфейсе продавца на 4 языках: «Консультант (ун. BOVI)». — `src/app/i18n/admin/catalog.ts`
2. **лишнее** — механизм «модуль в разработке» (`status: "planned"`) — все 55 модулей `available`; механизм живёт ради теста (`tests/planned-module.ts`). — `src/core/modules/registry.ts`
3. **лишнее** — предполётная проверка перевода клиента на v2 (`migration.server.ts`, страница «Переезд») нужна, пока есть клиенты на v1. — `src/app/operator/migration.server.ts`
4. **менять** — `admin._authed.products_.$id.tsx` (1 125 строк), `admin._authed.chat.tsx` (879), `settings/payments.tsx` (845), `admin._authed.vip.tsx` (811), `admin._authed.index.tsx` (791), `operator._authed.leads.tsx` (776). — `src/routes/`, `src/app/admin/settings/`
5. **хрупко** — 49 `eslint-disable react-hooks/exhaustive-deps` в компонентах (`giveaways-card`, `product-picker`, `community-dm`, …): устаревшие данные после смены магазина. — `src/app/admin/*.tsx`
6. **хрупко** — автопоиск лидов ходит в DuckDuckGo HTML-страницей: любая смена разметки — пустая выдача без ошибки. — `src/app/operator/hunt.server.ts`

## 22. Архитектура и слои

1. **менять** — ядро импортирует админку: `src/core/storefront/web-place.ts` → `@/app/admin/v4-today.server`. — `src/core/storefront/web-place.ts`
2. **менять** — каналы v4 импортируют админку: `src/v4/channels/gateway.server.ts` → `@/app/admin/v4-today.server`. — `src/v4/channels/gateway.server.ts`
3. **иначе** — v4 объявлен «новой платформой», но в `src/v4` 66 импортов из 30 модулей v3 (`@/core/*`, `@/channels/*`): Telegram-клиент, Zernio-клиент, настройки, цены ИИ, картинки, доступ к витрине. v4 не отделить от v3, v3 не убрать без v4. — `src/v4/**`
4. **иначе** — два хранилища одного магазина одновременно: витрина и настройки — `public`, заказы, покупатели, книга, каталог для бота — `v4`. Что-то продавец правит в одной схеме, а покупатель видит из другой (пп. 5.2, 6.5). — `src/core/storefront/*`, `src/v4/*`
5. **иначе** — правило «v4 не пишет `public`» нарушено в `milestone.ts` (баллы в `public.bot_users`). — `src/v4/seller/milestone.ts`
6. **менять** — `src/v4/README.md` ссылается на артефакты claude.ai как на источник решений 1–105; в репозитории их нет, проверить код против них нельзя. — `src/v4/README.md`

## 23. Мёртвый код и копии

1. **лишнее** — 3 файла не импортирует никто: `v4-friday.functions.ts`, `v4-milestone.functions.ts`, `v4-wednesday.functions.ts`. — `src/app/admin/`
2. **лишнее** — 19 файлов доходят только до тестов: `src/v4/transfer/*` (5), `src/v4/agent/{anthropic,speech}.server.ts`, `gates.ts`, `src/v4/screens/desks.ts`, `src/v4/seller/{friday,chat-invoice,day-summary}.ts`, `src/v4/test/*`, `src/core/consultant/pricelist/eval/*` (3), `src/core/billing/pay/phone.ts`, `src/core/storefront/main-button.ts`.
3. **лишнее** — 66 экспортов `src/v4` без использования в проде (полный список в приложении: `cutoverDecision`, `runCommentSends`, `enqueueBroadcast`, `forgetBuyer` и др.).
4. **лишнее** — третья копия «трек-номера»: `src/core/orders/tracking.ts` и `src/v4/core/tracking.ts` («перенос Б12 без его зависимостей»).
5. **лишнее** — третья копия промокодов: `src/core/discounts/*`, `src/v4/core/promo.ts` (+ `047-promo-codes.sql`) с тем же набором правил.
6. **лишнее** — три промпта продавца: `src/core/consultant/prompt.ts`, `src/core/consultant/pricelist/prompt.ts`, `src/v4/seller/prompt.ts`.
7. **лишнее** — три «повторить заказ»: `src/core/orders/reorder.ts`, `src/core/storefront/reorder.ts`, `052-reorder.sql` + `shop-turn.ts`.
8. **лишнее** — четыре «воронки» с разным смыслом и одним именем: `src/core/analytics/funnel.ts`, `src/core/courses/funnel.ts`, `src/core/funnel/funnel.ts`, `src/v4/channels/funnel.ts`.
9. **лишнее** — две расшифровки голоса: `src/core/speech/transcribe.server.ts` и `src/v4/agent/speech.server.ts`.
10. **лишнее** — три «помощника»: `src/core/assistant/*` (посты, описания), `src/v4/assistant/*`, `src/app/operator/v4-assistant.*`.

## 24. Тесты и проверки

1. **хрупко** — живые тесты (`tests/integration`, 48 файлов) пропускают себя без ключей; живой экзамен v4 (`v4-seller-eval.test.ts`) не запускается никогда — модели нет. — `tests/integration/`
2. **хрупко** — экзамен ИИ-продавца (95 сценариев) — на записанной модели: проверяет код вокруг модели, а не ответы. — `src/v4/seller/exam.test.ts`
3. **не готово** — теста «магазин переехал целиком» нет: `copy-from-public.test.ts` проверяет скрипт, но не связку «скрипт → вебхук → карточка → оплата → выдача» через PostgREST. — `src/v4/test/copy-from-public.test.ts`
4. **хрупко** — e2e v4 (6 спеков) — на подставной базе; `/api/img`, кроны и вебхуки v4 e2e не покрыты. — `tests/e2e/v4-*.spec.ts`
5. **хрупко** — тесты создают `v4.shops` прямым `insert` в 88 файлах; в проде такой записи не делает ни одна функция, кроме ручного скрипта. Тесты проходят там, где прод падает. — `src/v4/**/*.test.ts`, `src/app/admin/v4-*.test.ts`
6. **лишнее** — `tests/planned-module.ts` держит механизм, которым никто не пользуется (п. 21.2).
7. **хрупко** — снимок промпта продавца (`__snapshots__/seller-prompt.txt`) собран на каталоге Копилки из `src/v4/test/kopilka.ts`: правка общего промпта проверяется глазами одного клиента. — `src/v4/seller/__snapshots__/seller-prompt.txt`

## 25. Сборка, ветки, деплой

1. **хрупко** — ветка `v4` отстала от `master` на 12 коммитов прода (#289–#317: Gemini и шлюз ИИ, переезд Zernio, 429). Слияние затронет 41 файл, в том числе `engine.server.ts`, Zernio и `env.ts`. — `git log origin/v4..origin/master`
2. **хрупко** — `vercel.json` не собирает ветку `v4` нигде (`"v4": false`): код v4 ни разу не работал в настоящем окружении Vercel + Supabase. Первый запуск будет на проде. — `vercel.json`
3. **не готово** — 6 кронов v4 не в расписании (см. 8.1). — `vercel.json`

## 26. Языки и тексты

1. **хрупко** — в v4 фолбэк везде на `ru` вместо языка магазина (см. 4.3).
2. **не готово** — кыргызский (`ky`), который правила проекта допускают по желанию, в v4 не заведён ни в одном словаре (`CARD_LANGS`, `panel-texts`, `seller-chat`). — `src/v4/channels/card.ts`, `src/v4/screens/panel-texts.ts`
3. **хрупко** — подсказка продавцу в чате v4 обещает «уйдёт покупателю в течение минуты», а отправляет её крон `notify-now`, которого нет в расписании. Текст обещает больше кода. — `src/v4/channels/seller-chat.ts`

---

## Дыры: из-за чего флаг `v4` включит неполный магазин

1. **На проде (`master`) кода v4 нет.** Флаг `v4` там глушит бота (сообщения теряются), оплаты (404) и витрину. Сначала нужен деплой ветки, флаг — потом.
2. **Кроны v4 не в расписании.** Нет выдачи после оплаты, уведомлений продавцу, истечения заказов, добора Zernio, пауз воронок.
3. **Фото не открываются.** `/api/img` пускает только `v2`: витрина, Mini App и карточки в боте без картинок, карточка с фото в Telegram не доходит.
4. **Перенос неполный и только в тенге.** `copy-from-public.sql` пропускает товары не в KZT, не переносит описания, фото, категории, остатки, уроки, промокоды, автооплаты; физические товары становятся цифровыми.
5. **Нет строки магазина без ручного скрипта.** Без `copy_from_public` каждое сообщение падает на внешнем ключе.
6. **Схема должна быть применена вся (001–077) и открыта в API.** Частичная схема даёт 500 и тишину, а не понятный отказ.
7. **Нет настроек магазина на v4.** Токен, команда, Instagram/WhatsApp, доставка, ключи шлюзов — в закрытых страницах v3.
8. **Цифровой товар без файла.** Загрузки файла в панели v4 нет, файлы приходят только из переноса.
9. **Comment-to-DM v4 не работает.** Правил не пишет никто, отправку не вызывает никто.
10. **VIP-бот, публичный API, уроки на странице курса, «забрать данные» закрыты** для `v4`.
11. **Витрина и бот смотрят в разные каталоги.** Новый товар в панели v4 не виден на сайте; варианты, промокоды и подарки на сайте для v4 теряются.
12. **Мультивалюта пустая.** Курсов `fx_rates` не пишет никто: покупатель из другой страны получает «недоступно».
13. **ИИ на стоянке.** Покупатель v4 — только кнопки и словарь; голосовые — «напишите текстом»; помощник продавца не отвечает.
14. **Откат с v4 теряет всё новое.** Заказы и оплаты v4 при возврате флага на `v2` в v3 не попадут.
15. **Ветка v4 отстала от прода на 12 коммитов** (Gemini/шлюз ИИ, Zernio 429). Без слияния v4 вернёт старые ошибки Zernio.
