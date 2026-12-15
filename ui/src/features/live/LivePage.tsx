import { useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'

import type { CameraResponse } from '../../api/generated/types'
import { clearApiKey, isUnauthorizedAPIError, saveApiKey } from '../../api/client'
import { useCamerasQuery } from '../../api/hooks/useCamerasQuery'
import { ApiKeyGate } from '../../components/ui/ApiKeyGate'
import { Button } from '../../components/ui/Button'
import { Card } from '../../components/ui/Card'
import { EmptyState } from '../../components/ui/EmptyState'
import { ResponsivePageShell } from '../../components/ui/ResponsivePageShell'
import { describeCameraError } from '../cameras/presentation'
import { useSetupRedirect } from '../setup/useSetupRedirect'
import { LiveCameraCard } from './LiveCameraCard'
import { useCompactViewport } from './useCompactViewport'

const EMPTY_CAMERAS: CameraResponse[] = []

export function LivePage() {
  const { shouldRedirect, isChecking } = useSetupRedirect()
  const camerasQuery = useCamerasQuery()
  const cameras = camerasQuery.data ?? EMPTY_CAMERAS
  const unauthorized = isUnauthorizedAPIError(camerasQuery.error)
  const isCompactViewport = useCompactViewport()
  const [searchParams, setSearchParams] = useSearchParams()
  const cameraName = searchParams.get('camera')
  const filteredCamera = cameras.find((camera) => camera.name === cameraName)
  const visibleCameras = filteredCamera ? [filteredCamera] : cameras
  const [gridFocus, setGridFocus] = useState<string>()
  const focusedCameraName =
    visibleCameras.find((camera) => camera.name === gridFocus)?.name ?? visibleCameras[0]?.name

  // Remember the resolved camera for the mobile grid, including links and history navigation.
  if (filteredCamera && gridFocus !== filteredCamera.name) {
    setGridFocus(filteredCamera.name)
  }

  if (isChecking || shouldRedirect) {
    return null
  }

  function selectCameraFilter(name: string): void {
    const nextParams = new URLSearchParams(searchParams)
    if (name) {
      nextParams.set('camera', name)
    } else {
      nextParams.delete('camera')
    }
    setSearchParams(nextParams)
  }

  async function refreshCameras(): Promise<void> {
    await camerasQuery.refetch()
  }

  async function submitApiKey(apiKey: string): Promise<void> {
    saveApiKey(apiKey)
    await camerasQuery.refetch()
  }

  async function clearStoredApiKey(): Promise<void> {
    clearApiKey()
    await camerasQuery.refetch()
  }

  return (
    <ResponsivePageShell
      title="Live"
      className="live-page"
      actions={
        <>
          {cameras.length > 1 || filteredCamera ? (
            <select
              aria-label="Filter cameras"
              className="input live-camera-filter"
              value={filteredCamera?.name ?? ''}
              onChange={(event) => selectCameraFilter(event.target.value)}
            >
              <option value="">All cameras</option>
              {cameras.map(({ name }) => (
                <option key={name} value={name}>{name}</option>
              ))}
            </select>
          ) : null}
          <Button
            variant="ghost"
            aria-label="Refresh cameras"
            onClick={refreshCameras}
            disabled={camerasQuery.isFetching}
          >
            {camerasQuery.isFetching ? 'Refreshing…' : 'Refresh'}
          </Button>
        </>
      }
    >
      {unauthorized ? (
        <Card title="Authentication required">
          <ApiKeyGate
            busy={camerasQuery.isFetching}
            onSubmit={submitApiKey}
            onClear={clearStoredApiKey}
          />
        </Card>
      ) : null}

      {camerasQuery.error && !unauthorized ? (
        <Card title="Live view unavailable">
          <p className="error-text">{describeCameraError(camerasQuery.error)}</p>
        </Card>
      ) : null}

      {camerasQuery.isPending && cameras.length === 0 ? (
        <EmptyState
          title="Loading cameras"
          description="Checking configured cameras."
          tone="loading"
        />
      ) : null}

      {!camerasQuery.isPending && !camerasQuery.error && cameras.length === 0 ? (
        <EmptyState
          title="No cameras yet"
          description="Add a camera to start using live view."
          action={
            <Link className="button button--primary" to="/settings">
              Open Settings
            </Link>
          }
        />
      ) : null}

      {cameras.length > 0 ? (
        <div className="live-camera-list">
          {visibleCameras.map((camera) => (
            <LiveCameraCard
              key={camera.name}
              camera={camera}
              isCompactViewport={isCompactViewport}
              isFocused={focusedCameraName === camera.name}
              onFocusCamera={setGridFocus}
            />
          ))}
        </div>
      ) : null}
    </ResponsivePageShell>
  )
}
