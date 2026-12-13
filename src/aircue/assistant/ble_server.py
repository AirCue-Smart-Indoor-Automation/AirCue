"""GATT peripheral that exposes the assistant over Bluetooth Low Energy (Linux / BlueZ).

Uses the `bless` library, imported lazily. NOT yet run on real hardware: the BlueZ and `bless` calls
below follow the library's documented server API and must be verified on the target device
(Raspberry Pi or similar), including MTU negotiation and per-connection sessions.
"""
from __future__ import annotations

import asyncio
from typing import Any

from aircue.assistant.ble import MIN_MTU, RX_CHAR_UUID, SERVICE_UUID, TX_CHAR_UUID, BleSession
from aircue.assistant.service import AssistantService


async def serve_ble(service: AssistantService, advertise_name: str = "AirCue", mtu: int = MIN_MTU) -> None:
    from bless import (  # type: ignore[import-not-found]
        BlessGATTCharacteristic,
        BlessServer,
        GATTAttributePermissions,
        GATTCharacteristicProperties,
    )

    loop = asyncio.get_running_loop()
    server = BlessServer(name=advertise_name, loop=loop)

    def notify(chunk: bytes) -> None:
        server.get_characteristic(TX_CHAR_UUID).value = bytearray(chunk)
        server.update_value(SERVICE_UUID, TX_CHAR_UUID)

    # bless exposes one logical connection to the callbacks, so one session is kept at a time.
    session = BleSession(service, notify, mtu)

    def on_write(characteristic: BlessGATTCharacteristic, value: Any, **kwargs: Any) -> None:
        if str(characteristic.uuid).lower() == RX_CHAR_UUID:
            session.on_write(bytes(value))

    server.write_request_func = on_write
    await server.add_new_service(SERVICE_UUID)
    await server.add_new_characteristic(
        SERVICE_UUID,
        RX_CHAR_UUID,
        GATTCharacteristicProperties.write_without_response | GATTCharacteristicProperties.write,
        None,
        GATTAttributePermissions.writeable,
    )
    await server.add_new_characteristic(
        SERVICE_UUID,
        TX_CHAR_UUID,
        GATTCharacteristicProperties.read | GATTCharacteristicProperties.notify,
        bytearray(b""),
        GATTAttributePermissions.readable,
    )
    await server.start()
    try:
        await asyncio.Event().wait()  # run until cancelled
    finally:
        await server.stop()
