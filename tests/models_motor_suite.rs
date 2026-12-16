#[path = "models_motor_fixtures.rs"]
mod fixture;

use base64::{Engine, engine::general_purpose::STANDARD};
use deskdive::{
    desktop::{MouseButton, NormPoint, Observation, PointerState, Rect},
    models::{ModelError, Motor, MotorEvent, MotorGoal, MotorStatus, Target, motor},
};
use fixture::{ctx, observation, profile, ws};
use futures::{FutureExt, StreamExt, TryStreamExt, stream};
use serde_json::json;
use std::{sync::Arc, time::Duration};
use tokio::{
    net::TcpListener,
    sync::oneshot,
    time::{Instant, timeout},
};
use tokio_tungstenite::{
    accept_async,
    tungstenite::{Message, protocol::CloseFrame, protocol::frame::coding::CloseCode},
};

fn move_to(query: &str) -> MotorGoal {
    MotorGoal::Move {
        query: Target::Query(query.into()),
    }
}

fn locate(query: &str) -> MotorGoal {
    MotorGoal::Locate {
        query: Target::Query(query.into()),
    }
}

fn click_once(query: &str) -> MotorGoal {
    MotorGoal::Click {
        query: Target::Query(query.into()),
        button: MouseButton::Left,
        count: 1,
    }
}

#[tokio::test]
async fn direct_drag_resolves_both_endpoints_in_one_observation() {
    let motor = motor::build(&profile("direct", None), None).unwrap();
    let point = NormPoint { x: 1., y: 0. };
    let goal = MotorGoal::Drag {
        from: Target::Point(point),
        to: Target::Query(r#"{"bounds":{"x":-110,"y":95,"width":21,"height":11}}"#.into()),
    };
    let events: Vec<_> = motor
        .run(ctx(), goal, stream::iter([observation(42)]).boxed())
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        events,
        [
            MotorEvent::Target {
                observation_id: 42,
                point,
                bounds: None
            },
            MotorEvent::Target {
                observation_id: 42,
                point: NormPoint { x: 0.5, y: 0.5 },
                bounds: Some(Rect {
                    x: -110,
                    y: 95,
                    width: 21,
                    height: 11
                })
            },
            MotorEvent::Finished {
                status: MotorStatus::Completed
            },
        ]
    );
}

#[tokio::test]
async fn grounding_accepts_one_leading_thought_block_and_still_requires_complete_json() {
    let answers = [
        "  <think>looking\n{ignored}</think>\n{\"point\":[0.5,0.25]}",
        "<think></think>\n```json\n{\"point\":[0.5,0.25]}\n```",
        "<think>unfinished {\"point\":[0.5,0.25]}",
        "comment <think>x</think>{\"point\":[0.5,0.25]}",
        "<think>x</think>{\"point\":[0.5,0.25]} trailing",
        "<think>x</think><think>y</think>{\"point\":[0.5,0.25]}",
    ];
    let replies = answers
        .iter()
        .map(|s| json!({"choices":[{"message":{"content":s}}]}))
        .collect();
    let (url, requests) = fixture::http(replies).await;
    let motor = motor::build(&profile("openai-grounding", Some(url)), None).unwrap();
    for i in 0..answers.len() {
        let mut events = motor.run(
            ctx(),
            locate("Close"),
            stream::iter([observation(1)]).boxed(),
        );
        let result = events.try_next().await;
        if i < 2 {
            assert!(matches!(
                result.unwrap(),
                Some(MotorEvent::Target {
                    point: NormPoint { x: 0.5, y: 0.25 },
                    ..
                })
            ));
        } else {
            assert!(matches!(result, Err(ModelError::Protocol(_))));
        }
    }
    requests.await.unwrap();
}

#[tokio::test]
async fn openai_grounder_maps_pixels_and_normalized_boxes_back_to_the_display() {
    let (url, requests) = fixture::http(vec![
        json!({"choices":[{"message":{"content":r#"{"point":[25,40],"space":"pixel","bounds":[20,35,30,45]}"#}}]}),
        json!({"choices":[{"message":{"content":r#"{"bounds":[0.25,0.2,0.75,0.4]}"#}}]}),
    ]).await;
    let mut config = profile("openai-grounding", Some(format!("{url}/v1/")));
    config.model = Some("Holo-3.1".into());
    let motor = motor::build(&config, Some("test-token")).unwrap();
    for (point, bounds) in [
        (
            NormPoint { x: 0.25, y: 0.8 },
            Rect {
                x: -160,
                y: 120,
                width: 21,
                height: 21,
            },
        ),
        (
            NormPoint { x: 0.5, y: 0.3 },
            Rect {
                x: -150,
                y: 70,
                width: 101,
                height: 21,
            },
        ),
    ] {
        let events = motor
            .run(
                ctx(),
                locate("Downloads"),
                stream::iter([observation(23)]).boxed(),
            )
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(
            events,
            [
                MotorEvent::Target {
                    observation_id: 23,
                    point,
                    bounds: Some(bounds)
                },
                MotorEvent::Finished {
                    status: MotorStatus::Completed
                },
            ]
        );
    }
    for request in requests.await.unwrap() {
        assert!(
            request
                .headers
                .starts_with("POST /v1/chat/completions HTTP/1.1")
        );
        assert!(
            request
                .headers
                .to_lowercase()
                .contains("authorization: bearer test-token")
        );
        assert_eq!(request.body["model"], "Holo-3.1");
        let content = &request.body["messages"][0]["content"];
        assert!(content[0]["text"].as_str().unwrap().contains("Downloads"));
        let data = content[1]["image_url"]["url"].as_str().unwrap();
        let png = STANDARD
            .decode(data.strip_prefix("data:image/png;base64,").unwrap())
            .unwrap();
        let image = image::load_from_memory(&png).unwrap().into_rgba8();
        assert_eq!(image, *observation(23).frame);
    }
}

#[tokio::test]
async fn grounding_limits_the_image_to_an_explicit_roi_and_maps_back_to_source_pixels() {
    let (url, requests) = fixture::http(vec![json!({
        "choices":[{"message":{"content":r#"{"x":1,"y":0,"space":"normalized"}"#}}]
    })])
    .await;
    let motor = motor::build(&profile("openai-grounding", Some(url)), None).unwrap();
    let goal = locate(r#"{"query":"volume","roi":{"x":-150,"y":70,"width":101,"height":61}}"#);
    let mut events = motor.run(ctx(), goal, stream::iter([observation(28)]).boxed());
    assert_eq!(
        events.try_next().await.unwrap(),
        Some(MotorEvent::Target {
            observation_id: 28,
            point: NormPoint { x: 0.75, y: 0.2 },
            bounds: None,
        })
    );
    let requests = requests.await.unwrap();
    let content = &requests[0].body["messages"][0]["content"];
    let data = content[1]["image_url"]["url"].as_str().unwrap();
    let png = STANDARD
        .decode(data.strip_prefix("data:image/png;base64,").unwrap())
        .unwrap();
    assert_eq!(
        image::load_from_memory(&png)
            .unwrap()
            .into_rgba8()
            .dimensions(),
        (51, 31)
    );
}

#[tokio::test]
async fn oversized_frame_is_reduced_and_missing_or_invalid_targets_do_not_move() {
    let (url, requests) = fixture::http(vec![
        json!({"found":false}),
        json!({"point":[1.1,0.3],"space":"normalized"}),
        json!({"bounds":[30,20,50,55]}),
        json!({"choices":[]}),
    ])
    .await;
    let motor = motor::build(&profile("openai-grounding", Some(url)), None).unwrap();
    let mut obs = observation(11);
    obs.frame = Arc::new(image::RgbaImage::new(2560, 128));
    let mut events = motor.run(ctx(), locate("title"), stream::iter([obs]).boxed());
    assert_eq!(
        events.try_next().await.unwrap(),
        Some(MotorEvent::Finished {
            status: MotorStatus::TargetNotFound
        })
    );
    for _ in 0..3 {
        let mut events = motor.run(
            ctx(),
            locate("title"),
            stream::iter([observation(12)]).boxed(),
        );
        assert!(matches!(
            events.next().await,
            Some(Err(ModelError::Protocol(_)))
        ));
        assert!(events.next().await.is_none());
    }
    let requests = requests.await.unwrap();
    let data = requests[0].body["messages"][0]["content"][1]["image_url"]["url"]
        .as_str()
        .unwrap();
    let png = STANDARD
        .decode(data.strip_prefix("data:image/png;base64,").unwrap())
        .unwrap();
    assert_eq!(
        image::load_from_memory(&png)
            .unwrap()
            .into_rgba8()
            .dimensions(),
        (1280, 64)
    );
}

#[tokio::test]
async fn explicit_points_bypass_http_and_out_of_range_points_fail() {
    let motor = motor::build(
        &profile("openai-grounding", Some("http://127.0.0.1:1".into())),
        None,
    )
    .unwrap();
    let run = |x| {
        motor.run(
            ctx(),
            MotorGoal::Move {
                query: Target::Point(NormPoint { x, y: 0.2 }),
            },
            stream::iter([observation(99)]).boxed(),
        )
    };
    assert!(matches!(
        run(0.5).next().await,
        Some(Ok(MotorEvent::Target {
            observation_id: 99,
            ..
        }))
    ));
    for x in [-1., 1.001, f64::NAN] {
        assert!(matches!(
            run(x).next().await,
            Some(Err(ModelError::Config(_)))
        ));
    }
}

#[tokio::test]
async fn cancellation_aborts_http_in_flight_and_deadlines_bound_waits_for_input() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let motor = motor::build(&profile("openai-grounding", Some(url)), None).unwrap();
    let context = ctx();
    let cancel = context.cancellation_token.clone();
    let mut events = motor.run(
        context,
        locate("File"),
        stream::iter([observation(7)]).boxed(),
    );
    let task = tokio::spawn(async move { events.next().await });
    let (mut socket, _) = timeout(Duration::from_secs(2), listener.accept())
        .await
        .unwrap()
        .unwrap();
    fixture::request(&mut socket).await;
    cancel.cancel();
    assert!(matches!(
        timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap(),
        Some(Err(ModelError::Cancelled))
    ));
    let mut context = ctx();
    context.deadline = Instant::now() + Duration::from_millis(10);
    let mut events = motor.run(context, locate("File"), stream::pending().boxed());
    assert!(matches!(
        events.next().await,
        Some(Err(ModelError::DeadlineExceeded))
    ));
}

#[tokio::test]
async fn dexter_v106_round_trip_preserves_the_observation_and_capture_relative_offsets() {
    let (tcp, url) = ws::listener().await;
    let server = tokio::spawn(async move {
        let (mut socket, sid) = ws::begin(tcp).await;
        assert_eq!(sid, "lane-d");
        let obs = ws::ack(&mut socket, &sid).await;
        assert_eq!(obs["observation_id"], 705);
        assert_eq!(obs["frame_id"], 0);
        assert_eq!(obs["request"], true);
        assert_eq!(obs["state"], json!([0.25, 0.75, 0., 1., -1.]));
        ws::send(&mut socket, ws::actions(&obs, "complete")).await;
        ws::end(&mut socket, &sid).await;
    });
    let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
    let mut obs = observation(705);
    obs.pointer = Some(PointerState {
        point: NormPoint { x: 0.25, y: 0.75 },
        left: false,
        right: true,
        scroll: -1,
    });
    let events = motor
        .run(ctx(), move_to("Edit"), stream::iter([obs]).boxed())
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    server.await.unwrap();
    assert_eq!(events.len(), 2);
    let MotorEvent::Samples {
        observation_id,
        timed_pointer_states: rows,
    } = &events[0]
    else {
        panic!("no pointer trajectory");
    };
    assert_eq!(*observation_id, 705);
    assert_eq!(
        rows.iter()
            .map(|row| row.offset.as_nanos())
            .collect::<Vec<_>>(),
        [66_666_667, 100_000_000, 133_333_333, 166_666_667]
    );
    assert_eq!(
        rows[2].state,
        PointerState {
            point: NormPoint { x: 0.5, y: 0.6 },
            left: true,
            right: false,
            scroll: 1
        }
    );
    assert_eq!(
        rows[3].state,
        PointerState {
            point: NormPoint { x: 0.7, y: 0.8 },
            left: false,
            right: true,
            scroll: -2
        }
    );
    assert_eq!(
        events[1],
        MotorEvent::Finished {
            status: MotorStatus::Completed
        }
    );
}

async fn open_dexter_session(tcp: &TcpListener, (w, h): (u32, u32), sid: &str) -> ws::Socket {
    let (tcp, _) = timeout(Duration::from_secs(3), tcp.accept())
        .await
        .unwrap()
        .unwrap();
    let mut socket = accept_async(tcp).await.unwrap();
    assert_eq!(
        ws::receive(&mut socket, "config").await.fields["protocol_version"],
        106
    );
    ws::send(
        &mut socket,
        json!({
            "type":"server_config", "protocol_version":106, "control_hz":30,
            "image_schedule":{"request_stride":4, "image_on_every_capture":true},
            "combine":{"name":"play_steps"},
            "play":{"button_threshold":0.5, "scroll_threshold":0.5, "scroll_gain":1., "cursor_deadzone":0.}
        }),
    )
    .await;
    let view = ws::receive(&mut socket, "view").await.fields;
    let capture = json!({"x":-200,"y":50,"w":w,"h":h});
    assert_eq!(view["display"], capture);
    assert_eq!(view["wanted"], capture);
    ws::send(&mut socket, json!({"type":"view_set", "capture":capture})).await;
    let warmup = ws::receive(&mut socket, "warmup").await;
    assert_eq!(
        image::load_from_memory(&warmup.frame)
            .unwrap()
            .into_rgb8()
            .dimensions(),
        (w, h)
    );
    ws::send(&mut socket, json!({"type":"warmup_done"})).await;
    begin_dexter_session(&mut socket, sid, "Move the pointer to Edit").await;
    socket
}

async fn begin_dexter_session(socket: &mut ws::Socket, sid: &str, expected: &str) {
    assert_eq!(
        ws::receive(socket, "session_begin").await.fields["session_id"],
        sid
    );
    ws::send(socket, json!({"type":"session_ready", "session_id":sid})).await;
    let instruction = ws::receive(socket, "instruction").await.fields;
    assert_eq!(instruction["session_id"], sid);
    assert_eq!(instruction["frame_id"], 0);
    assert_eq!(instruction["text"], expected);
}

async fn complete_dexter_session(socket: &mut ws::Socket, sid: &str, id: u64) {
    let sid = json!(sid);
    let obs = ws::ack(socket, &sid).await;
    assert_eq!(obs["observation_id"], id);
    assert_eq!(obs["frame_id"], 0);
    assert_eq!(obs["request"], true);
    ws::send(socket, ws::actions(&obs, "complete")).await;
    ws::end(socket, &sid).await;
}

async fn expect_dexter_close(socket: &mut ws::Socket) {
    assert!(matches!(
        timeout(Duration::from_secs(3), socket.next()).await,
        Ok(Some(Ok(Message::Close(_))))
    ));
}

async fn assert_dexter_completed(motor: &dyn Motor, sid: &str, obs: Observation) {
    assert_dexter_goal_completed(motor, sid, move_to("Edit"), obs).await;
}

async fn assert_dexter_goal_completed(
    motor: &dyn Motor,
    sid: &str,
    goal: MotorGoal,
    obs: Observation,
) {
    let mut context = ctx();
    context.session_id = sid.into();
    let id = obs.observation_id;
    let events = motor
        .run(context, goal, stream::iter([obs]).boxed())
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert!(matches!(
        events.as_slice(),
        [MotorEvent::Samples { observation_id, .. }, MotorEvent::Finished { status: MotorStatus::Completed }]
            if *observation_id == id
    ));
}

#[tokio::test]
async fn dexter_reuses_one_warm_connection_for_sequential_goals() {
    let (tcp, url) = ws::listener().await;
    let server = tokio::spawn(async move {
        let mut socket = open_dexter_session(&tcp, (101, 51), "first").await;
        complete_dexter_session(&mut socket, "first", 1).await;
        begin_dexter_session(
            &mut socket,
            "second",
            "Click Save with the Left button 1 time(s)",
        )
        .await;
        complete_dexter_session(&mut socket, "second", 2).await;
        assert!(tcp.accept().now_or_never().is_none());
    });
    let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
    assert_dexter_completed(motor.as_ref(), "first", observation(1)).await;
    let click = MotorGoal::Click {
        query: Target::Query("Save".into()),
        button: MouseButton::Left,
        count: 1,
    };
    assert_dexter_goal_completed(motor.as_ref(), "second", click, observation(2)).await;
    server.await.unwrap();
}

#[tokio::test]
async fn dexter_replaces_the_warm_connection_when_frame_dimensions_change() {
    let (tcp, url) = ws::listener().await;
    let server = tokio::spawn(async move {
        let mut socket = open_dexter_session(&tcp, (101, 51), "first").await;
        complete_dexter_session(&mut socket, "first", 1).await;
        expect_dexter_close(&mut socket).await;
        let mut socket = open_dexter_session(&tcp, (120, 60), "second").await;
        complete_dexter_session(&mut socket, "second", 2).await;
    });
    let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
    assert_dexter_completed(motor.as_ref(), "first", observation(1)).await;
    let mut resized = observation(2);
    resized.frame = Arc::new(image::RgbaImage::new(120, 60));
    assert_dexter_completed(motor.as_ref(), "second", resized).await;
    server.await.unwrap();
}

#[tokio::test]
async fn dexter_reconnects_after_an_idle_tcp_drop_or_websocket_close() {
    for code in [
        None,
        Some(CloseCode::Normal),
        Some(CloseCode::Away),
        Some(CloseCode::Error),
    ] {
        let (tcp, url) = ws::listener().await;
        let (closed, idle) = oneshot::channel();
        let server = tokio::spawn(async move {
            let mut first = open_dexter_session(&tcp, (101, 51), "first").await;
            complete_dexter_session(&mut first, "first", 1).await;
            if let Some(code) = code {
                first
                    .close(Some(CloseFrame {
                        code,
                        reason: "idle".into(),
                    }))
                    .await
                    .unwrap();
            } else {
                drop(first);
            }
            closed.send(()).unwrap();
            let mut second = open_dexter_session(&tcp, (101, 51), "second").await;
            complete_dexter_session(&mut second, "second", 2).await;
        });
        let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
        assert_dexter_completed(motor.as_ref(), "first", observation(1)).await;
        idle.await.unwrap();
        assert_dexter_completed(motor.as_ref(), "second", observation(2)).await;
        server.await.unwrap();
    }
}

#[tokio::test]
async fn dexter_preserves_warm_close_rejections_and_opens_fresh_for_the_next_goal() {
    for code in [4400_u16, 1002, 1008] {
        let (tcp, url) = ws::listener().await;
        let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
        let (mut socket, ()) = tokio::join!(
            async {
                let mut socket = open_dexter_session(&tcp, (101, 51), "first").await;
                complete_dexter_session(&mut socket, "first", 1).await;
                socket
            },
            assert_dexter_completed(motor.as_ref(), "first", observation(1))
        );
        socket
            .close(Some(CloseFrame {
                code: code.into(),
                reason: "rejected".into(),
            }))
            .await
            .unwrap();

        let mut context = ctx();
        context.session_id = "second".into();
        let mut output = motor.run(
            context,
            move_to("Edit"),
            stream::iter([observation(2)]).boxed(),
        );
        tokio::select! {
            _ = tcp.accept() => panic!("unexpected reconnect after close {code}"),
            result = timeout(Duration::from_secs(3), output.next()) => assert!(matches!(
                result.unwrap(),
                Some(Err(ModelError::Protocol(reason))) if reason == format!("VLA closed with code {code}")
            )),
        }
        assert!(output.next().await.is_none());
        assert!(tcp.accept().now_or_never().is_none());

        tokio::join!(
            async {
                let mut fresh = open_dexter_session(&tcp, (101, 51), "third").await;
                complete_dexter_session(&mut fresh, "third", 3).await;
            },
            assert_dexter_completed(motor.as_ref(), "third", observation(3))
        );
    }
}

#[tokio::test]
async fn dexter_reports_invalid_warm_session_replies_without_reconnecting() {
    for reply in [
        json!({"type":"session_ready", "session_id":"wrong"}),
        json!({"type":"warmup_done"}),
    ] {
        let (tcp, url) = ws::listener().await;
        let server = tokio::spawn(async move {
            let mut socket = open_dexter_session(&tcp, (101, 51), "first").await;
            complete_dexter_session(&mut socket, "first", 1).await;
            assert_eq!(
                ws::receive(&mut socket, "session_begin").await.fields["session_id"],
                "second"
            );
            ws::send(&mut socket, reply).await;
            (tcp, socket)
        });
        let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
        assert_dexter_completed(motor.as_ref(), "first", observation(1)).await;
        let mut context = ctx();
        context.session_id = "second".into();
        let mut output = motor.run(
            context,
            move_to("Edit"),
            stream::iter([observation(2)]).boxed(),
        );
        assert!(matches!(
            output.next().await,
            Some(Err(ModelError::Protocol(reason))) if reason == "Expected matching session_ready"
        ));
        assert!(output.next().await.is_none());
        let (tcp, _socket) = server.await.unwrap();
        assert!(tcp.accept().now_or_never().is_none());
    }
}

#[tokio::test]
async fn dexter_streams_history_while_waiting_and_skips_inference_between_requests() {
    let (tcp, url) = ws::listener().await;
    let server = tokio::spawn(async move {
        let (mut socket, sid) = ws::begin(tcp).await;
        let first = ws::ack(&mut socket, &sid).await;
        let mut second = None;
        for i in 1..=4 {
            let obs = ws::ack(&mut socket, &sid).await;
            assert_eq!(obs["frame_id"], i);
            assert_eq!(obs["request"], i == 4);
            if i == 3 {
                ws::send(&mut socket, ws::actions(&first, "none")).await;
            }
            if i == 4 {
                second = Some(obs);
            }
        }
        let obs = second.unwrap();
        assert_eq!(obs["t"], 0.2);
        assert_eq!(obs["observation_id"], 9040);
        let mut action = ws::actions(&obs, "none");
        action["first_frame_id"] = json!(7);
        ws::send(&mut socket, action).await;
        ws::end(&mut socket, &sid).await;
    });
    let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
    let start = Instant::now();
    let frames = (0..=4).map(move |i| {
        let mut obs = observation(9000 + i * 10);
        obs.captured_at = start + Duration::from_millis(i * 50);
        obs
    });
    let events = motor
        .run(ctx(), move_to("Edit"), stream::iter(frames).boxed())
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    server.await.unwrap();
    assert!(matches!(
        &events[0],
        MotorEvent::Samples {
            observation_id: 9000,
            ..
        }
    ));
    assert!(
        matches!(&events[1], MotorEvent::Samples { observation_id: 9040, timed_pointer_states }
        if timed_pointer_states[0].offset == Duration::from_millis(100))
    );
    assert_eq!(
        events[2],
        MotorEvent::Finished {
            status: MotorStatus::Completed
        }
    );
}

#[tokio::test]
async fn dexter_rejects_a_refused_view_and_a_version_mismatch_before_warmup() {
    for refused in [true, false] {
        let (tcp, url) = ws::listener().await;
        let server = tokio::spawn(async move {
            let mut socket = ws::connect(tcp).await;
            if refused {
                ws::view(&mut socket).await;
                ws::send(
                    &mut socket,
                    json!({"type":"view_refused","reason":"invalid capture"}),
                )
                .await;
            } else {
                ws::send(
                    &mut socket,
                    json!({"type":"server_config","protocol_version":105}),
                )
                .await;
            }
        });
        let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
        let mut output = motor.run(
            ctx(),
            move_to("Edit"),
            stream::iter([observation(4)]).boxed(),
        );
        let Some(Err(ModelError::Protocol(reason))) = output.next().await else {
            panic!("expected protocol error")
        };
        if refused {
            assert!(reason.contains("invalid capture"));
        }
        assert!(output.next().await.is_none());
        server.await.unwrap();
    }
}

#[tokio::test]
async fn dexter_ends_a_cancelled_session_and_opens_a_fresh_connection() {
    let (tcp, url) = ws::listener().await;
    let context = ctx();
    let token = context.cancellation_token.clone();
    let server = tokio::spawn(async move {
        let mut socket = open_dexter_session(&tcp, (101, 51), "lane-d").await;
        let sid = json!("lane-d");
        ws::ack(&mut socket, &sid).await;
        token.cancel();
        ws::end(&mut socket, &sid).await;
        expect_dexter_close(&mut socket).await;
        let mut socket = open_dexter_session(&tcp, (101, 51), "next").await;
        complete_dexter_session(&mut socket, "next", 10).await;
    });
    let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
    let input = stream::iter([observation(9)])
        .chain(stream::pending())
        .boxed();
    let mut events = motor.run(context, move_to("Edit"), input);
    assert!(matches!(
        events.next().await,
        Some(Err(ModelError::Cancelled))
    ));
    assert!(events.next().await.is_none());
    assert_dexter_completed(motor.as_ref(), "next", observation(10)).await;
    server.await.unwrap();
}

#[tokio::test]
async fn dexter_reports_a_bad_session_end_and_opens_a_fresh_connection() {
    let (tcp, url) = ws::listener().await;
    let server = tokio::spawn(async move {
        let mut socket = open_dexter_session(&tcp, (101, 51), "lane-d").await;
        let obs = ws::ack(&mut socket, &json!("lane-d")).await;
        ws::send(&mut socket, ws::actions(&obs, "complete")).await;
        assert_eq!(
            ws::receive(&mut socket, "session_end").await.fields["session_id"],
            "lane-d"
        );
        ws::send(
            &mut socket,
            json!({"type":"session_ended", "session_id":"wrong"}),
        )
        .await;
        expect_dexter_close(&mut socket).await;
        let mut socket = open_dexter_session(&tcp, (101, 51), "next").await;
        complete_dexter_session(&mut socket, "next", 2).await;
    });
    let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
    let mut output = motor.run(
        ctx(),
        move_to("Edit"),
        stream::iter([observation(1)]).boxed(),
    );
    assert!(matches!(
        output.try_next().await.unwrap(),
        Some(MotorEvent::Samples {
            observation_id: 1,
            ..
        })
    ));
    assert!(matches!(
        output.next().await,
        Some(Err(ModelError::Protocol(reason))) if reason == "Expected matching session_ended"
    ));
    assert!(output.next().await.is_none());
    assert_dexter_completed(motor.as_ref(), "next", observation(2)).await;
    server.await.unwrap();
}

#[tokio::test]
async fn dexter_drops_mismatched_and_malformed_actions_before_emitting_any_rows() {
    for (field, value) in [
        ("observation_id", json!(2)),
        ("read_frame_id", json!(10)),
        ("first_frame_id", json!(0)),
        ("rows", json!([[0.1, 0.1, 1, 0, 0]])),
        ("session_id", json!("other")),
        ("step_status", json!("unknown")),
    ] {
        let (tcp, url) = ws::listener().await;
        let server = tokio::spawn(async move {
            let (mut socket, sid) = ws::begin(tcp).await;
            let obs = ws::ack(&mut socket, &sid).await;
            let mut packet = ws::actions(&obs, "complete");
            packet[field] = value;
            ws::send(&mut socket, packet).await;
            ws::end(&mut socket, &sid).await;
        });
        let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
        let mut events = motor.run(
            ctx(),
            move_to("Edit"),
            stream::iter([observation(1)]).boxed(),
        );
        assert!(
            matches!(events.next().await, Some(Err(ModelError::Protocol(_)))),
            "{field}"
        );
        assert!(events.next().await.is_none());
        server.await.unwrap();
    }
}

#[tokio::test]
async fn cancelled_drag_stops_after_one_terminal_error() {
    let motor = motor::build(&profile("direct", None), None).unwrap();
    let context = ctx();
    let cancel = context.cancellation_token.clone();
    let point = Target::Point(NormPoint { x: 0.4, y: 0.2 });
    let goal = MotorGoal::Drag {
        from: point.clone(),
        to: point,
    };
    let mut output = motor.run(context, goal, stream::iter([observation(3)]).boxed());
    assert!(matches!(
        output.next().await,
        Some(Ok(MotorEvent::Target { .. }))
    ));
    cancel.cancel();
    assert!(matches!(
        output.next().await,
        Some(Err(ModelError::Cancelled))
    ));
    assert!(output.next().await.is_none());
}

#[tokio::test]
async fn dexter_locate_never_sends_actuation_to_the_control_loop() {
    let (tcp, url) = ws::listener().await;
    let server = tokio::spawn(async move {
        let (mut socket, sid) = ws::begin(tcp).await;
        let obs = ws::ack(&mut socket, &sid).await;
        ws::send(&mut socket, ws::actions(&obs, "complete")).await;
        ws::end(&mut socket, &sid).await;
    });
    let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
    let events = motor
        .run(
            ctx(),
            locate("Editor"),
            stream::iter([observation(712)]).boxed(),
        )
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    server.await.unwrap();
    assert_eq!(
        events,
        [
            MotorEvent::Target {
                observation_id: 712,
                point: NormPoint { x: 0.7, y: 0.8 },
                bounds: None
            },
            MotorEvent::Finished {
                status: MotorStatus::Completed
            },
        ]
    );
}

#[tokio::test]
async fn pixel_rect_sizes_and_explicit_units_are_respected_even_at_the_origin() {
    let (endpoint, server) = fixture::http(vec![
        json!({"point":{"x":1,"y":1}, "normalized":false,
               "bounds":{"x":0,"y":0,"width":3,"height":3}}),
        json!({"point":[1.25,0.5],"normalized":true}),
    ])
    .await;
    let motor = motor::build(&profile("openai-grounding", Some(endpoint)), None).unwrap();
    let run = || {
        motor.run(
            ctx(),
            locate("corner"),
            stream::iter([observation(8)]).boxed(),
        )
    };
    assert_eq!(
        run().try_next().await.unwrap(),
        Some(MotorEvent::Target {
            observation_id: 8,
            point: NormPoint { x: 0.01, y: 0.02 },
            bounds: Some(Rect {
                x: -200,
                y: 50,
                width: 5,
                height: 5
            }),
        })
    );
    assert!(matches!(
        run().next().await,
        Some(Err(ModelError::Protocol(_)))
    ));
    server.await.unwrap();
}

#[tokio::test]
async fn dexter_impossible_and_mismatched_acks_never_release_an_action_burst() {
    for wrong_ack in [true, false] {
        let (tcp, url) = ws::listener().await;
        let server = tokio::spawn(async move {
            let (mut socket, sid) = ws::begin(tcp).await;
            if wrong_ack {
                ws::receive(&mut socket, "obs").await;
                ws::send(
                    &mut socket,
                    json!({
                        "type":"obs_ack", "session_id":sid, "frame_id":1,
                    }),
                )
                .await;
            } else {
                let obs = ws::ack(&mut socket, &sid).await;
                ws::send(&mut socket, ws::actions(&obs, "impossible")).await;
            }
            ws::end(&mut socket, &sid).await;
        });
        let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
        let mut output = motor.run(
            ctx(),
            move_to("Edit"),
            stream::iter([observation(9)]).boxed(),
        );
        let event = output.next().await.unwrap();
        if wrong_ack {
            assert!(matches!(event, Err(ModelError::Protocol(_))));
        } else {
            assert_eq!(
                event.unwrap(),
                MotorEvent::Finished {
                    status: MotorStatus::TargetNotFound
                }
            );
        }
        assert!(output.next().await.is_none());
        server.await.unwrap();
    }
}

#[tokio::test]
async fn dropping_an_open_stream_ends_a_session_waiting_for_more_input() {
    let (tcp, url) = ws::listener().await;
    let server = tokio::spawn(async move {
        let (mut socket, sid) = ws::begin(tcp).await;
        let obs = ws::ack(&mut socket, &sid).await;
        ws::send(&mut socket, ws::actions(&obs, "none")).await;
        ws::end(&mut socket, &sid).await;
    });
    let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
    let frames = stream::iter([observation(13)])
        .chain(stream::pending())
        .boxed();
    let mut output = motor.run(ctx(), move_to("Edit"), frames);
    assert!(matches!(
        output.next().await,
        Some(Ok(MotorEvent::Samples { .. }))
    ));
    drop(output);
    server.await.unwrap();
}

#[tokio::test]
async fn dexter_deadline_interrupts_inference_and_ends_the_live_session() {
    let (tcp, url) = ws::listener().await;
    let server = tokio::spawn(async move {
        let (mut socket, sid) = ws::begin(tcp).await;
        ws::ack(&mut socket, &sid).await;
        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(6)).await;
        tokio::time::resume();
        ws::end(&mut socket, &sid).await;
    });
    let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
    let mut output = motor.run(
        ctx(),
        move_to("Edit"),
        stream::iter([observation(9)]).boxed(),
    );
    assert!(matches!(
        output.next().await,
        Some(Err(ModelError::DeadlineExceeded))
    ));
    server.await.unwrap();
}

#[tokio::test]
async fn http_rejection_does_not_echo_credentials_or_the_service_response() {
    use tokio::io::AsyncWriteExt;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        fixture::request(&mut socket).await;
        socket
            .write_all(b"HTTP/1.1 503 Unavailable\r\nContent-Length: 9\r\n\r\ntest-body")
            .await
            .unwrap();
    });
    let motor = motor::build(
        &profile("openai-grounding", Some(endpoint)),
        Some("test-key"),
    )
    .unwrap();
    let mut output = motor.run(
        ctx(),
        locate("Edit"),
        stream::iter([observation(10)]).boxed(),
    );
    let Some(Err(ModelError::Transport(reason))) = output.next().await else {
        panic!("expected transport failure")
    };
    assert!(reason.contains("503"));
    assert!(!reason.contains("test-body") && !reason.contains("test-key"));
    server.await.unwrap();
}

#[tokio::test]
async fn unsolicited_actions_are_rejected_even_when_the_capture_stream_is_idle() {
    let (tcp, url) = ws::listener().await;
    let server = tokio::spawn(async move {
        let (mut socket, sid) = ws::begin(tcp).await;
        let obs = ws::ack(&mut socket, &sid).await;
        ws::send(&mut socket, json!({"type":"keepalive"})).await;
        ws::send(&mut socket, ws::actions(&obs, "none")).await;
        ws::send(&mut socket, ws::actions(&obs, "none")).await;
        ws::end(&mut socket, &sid).await;
    });
    let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
    let frames = stream::iter([observation(88)])
        .chain(stream::pending())
        .boxed();
    let mut output = motor.run(ctx(), move_to("Edit"), frames);
    assert!(matches!(
        output.next().await,
        Some(Ok(MotorEvent::Samples { .. }))
    ));
    assert!(matches!(
        timeout(Duration::from_secs(1), output.next()).await,
        Ok(Some(Err(ModelError::Protocol(_))))
    ));
    server.await.unwrap();
}

#[tokio::test]
async fn dexter_finishes_a_click_on_its_press_when_the_step_status_stays_none() {
    let (tcp, url) = ws::listener().await;
    let server = tokio::spawn(async move {
        let (mut socket, sid) = ws::begin(tcp).await;
        let obs = ws::ack(&mut socket, &sid).await;
        ws::send(&mut socket, ws::actions(&obs, "none")).await;
        ws::end(&mut socket, &sid).await;
    });
    let motor = motor::build(&profile("vla-msgpack", Some(url)), None).unwrap();
    let frames = stream::iter([observation(77)])
        .chain(stream::pending())
        .boxed();
    let events = motor
        .run(ctx(), click_once("Edit"), frames)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert!(matches!(
        &events[0],
        MotorEvent::Samples {
            observation_id: 77,
            ..
        }
    ));
    assert_eq!(
        events[1],
        MotorEvent::Finished {
            status: MotorStatus::Completed
        }
    );
    server.await.unwrap();
}
